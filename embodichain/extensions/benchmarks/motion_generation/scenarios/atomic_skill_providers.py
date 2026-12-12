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

"""Atomic Skill case providers for OpenDoor, Pour, AxisAlign and PushObject.

Each provider freezes the scene, the grasp and the poses the skill passes
through while the case manifest is built, so every planner is scored on the
same task.  Task success is read from the replayed scene: the hinge angle at
the end of the opening segment, the peak object rotation while pouring, the
held object's axis after alignment, and the pushed object's final pose.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from embodichain.compute.geometry import nearest_half_turn_pose, rotate_rigid_grasp
from embodichain.compute.kinematics import pose_error

from embodichain.lab.sim.atomic_skills import (
    GRASP_COMMAND,
    SkillInvocation,
    Affordance,
    AxisAlignAffordance,
    AxisAlignGoal,
    AxisAlignOptions,
    GraspGoal,
    MotionPolicy,
    ObjectSemantics,
    ObservedArticulationJointState,
    OpenDoorAffordance,
    OpenDoorGoal,
    OpenDoorOptions,
    PickUpOptions,
    PourGoal,
    PourOptions,
    PushObjectGoal,
    PushObjectOptions,
    SceneSnapshot,
)
from embodichain.lab.sim.atomic_skills._grasp_selection import pre_grasp_pose
from embodichain.lab.sim.atomic_skills.plans import CompiledTrajectory
from embodichain.utils.math import axis_angle_to_rotation_matrix, pose_inv

from ..atomic_skill import AtomicSkillCaseProvider
from ..config import SuiteCfg, TrackCfg
from ..contracts import PhysicalEvaluation, ReplayObservationWindow
from ..evaluation import StageEvidence, evaluate_skill_stage_batch
from ..models import BenchmarkCase, CaseOutcome
from .atomic_case_utils import (
    _pre_pick_pose,
    TOP_DOWN_ROTATION,
    atomic_case_id,
    case_hand_qpos,
    case_name,
    case_pose,
    difficulty,
    float_vector,
    folded_object_yaw,
    hand_command_override,
    randomization_parameters,
    randomized_vector_batch,
    snapshot_case_qpos,
)
from ..contracts import ExecutionObservation
from .atomic_grasps import _AntipodalGraspSearchError
from .atomic_policy import benchmark_motion_policy
from .atomic_evaluation import (
    _grasp_stage_evidence,
    gripper_holding,
    gripper_released,
    merge_stage_evidence_batches,
    minimum_height_above_initial_support,
    replay_trace,
    signed_rotation_about_axis,
    stage_evidence_batch,
    trace_validity,
)
from ..atomic_skill import register_atomic_skill_provider

if TYPE_CHECKING:
    from ..config import ProtocolCfg
    from ..planners.base import PlannerAdapter
    from .atomic_objects import AtomicObjectHandle
    from .atomic_skill import AtomicSkillScenario

__all__: list[str] = []

_TASK_POSITION_TOLERANCE_M = 0.01


class _OpenDoorEvaluator:
    """Evaluate hinge engagement, opening, and measured gripper release."""

    def evaluate(
        self,
        case: BenchmarkCase,
        observation: ExecutionObservation,
        motion_outcomes: tuple[CaseOutcome, ...],
    ) -> tuple[PhysicalEvaluation, ...]:
        del motion_outcomes
        actuation = replay_trace(observation, "door_actuation")
        release = replay_trace(observation, "door_release")
        if actuation is None or actuation.articulation_joint is None:
            return evaluate_skill_stage_batch(
                "open_door", tuple({} for _ in range(case.batch_size))
            )
        joint = actuation.articulation_joint
        opened_error = (
            joint[-1] - float(case.case_parameters["target_joint_position"])
        ).abs()
        batches: list[Sequence[Mapping[str, StageEvidence]]] = [
            _grasp_stage_evidence(
                case, observation, replay_trace(observation, "door_grasp")
            ),
            stage_evidence_batch(
                valid_mask=trace_validity(actuation, observation=observation),
                stage_id="opened",
                window="actuation_end",
                measurements={"hinge_angle_error_rad": opened_error},
                method="hinge_segment_end",
            ),
        ]
        if release is not None:
            part = next(iter(observation.gripper_open_qpos), "")
            released = gripper_released(release, observation, part)
            if released is not None:
                batches.append(
                    stage_evidence_batch(
                        valid_mask=trace_validity(release, observation=observation),
                        stage_id="released",
                        window="release_end",
                        measurements={"release_established": released},
                        method="gripper_joint_state",
                        source="measured_proxy",
                    )
                )
        return evaluate_skill_stage_batch(
            "open_door", merge_stage_evidence_batches(*batches)
        )


class _PourEvaluator:
    """Evaluate tilt, return orientation, settled lift and retention."""

    def evaluate(
        self,
        case: BenchmarkCase,
        observation: ExecutionObservation,
        motion_outcomes: tuple[CaseOutcome, ...],
    ) -> tuple[PhysicalEvaluation, ...]:
        del motion_outcomes
        actuation = replay_trace(observation, "pour_actuation")
        settle = replay_trace(observation, "pour_settle")
        batches: list[Sequence[Mapping[str, StageEvidence]]] = []
        if actuation is not None and actuation.object_pose is not None:
            poses = actuation.object_pose
            axis = torch.as_tensor(
                case.case_parameters["object_rotation_axis"],
                dtype=poses.dtype,
                device=poses.device,
            )
            axis = axis / torch.linalg.vector_norm(axis)
            reference = torch.as_tensor(
                case.case_parameters["object_initial_pose"],
                dtype=poses.dtype,
                device=poses.device,
            )[:, :3, :3]
            world_axis = reference @ axis
            angles = torch.stack(
                [
                    signed_rotation_about_axis(reference, pose[:, :3, :3], world_axis)
                    for pose in poses
                ]
            )
            sign = float(case.case_parameters.get("object_rotation_sign", 1.0))
            peak = (angles * sign).amax(dim=0)
            error = (peak - abs(float(case.case_parameters["rotate_angle_rad"]))).abs()
            min_height = minimum_height_above_initial_support(actuation, case)
            if min_height is not None:
                batches.append(
                    stage_evidence_batch(
                        valid_mask=trace_validity(actuation, observation=observation),
                        stage_id="poured",
                        window="actuation_interval",
                        measurements={
                            "peak_signed_axis_angle_error_rad": error,
                            "min_height_above_support_m": min_height,
                        },
                        method="object_pose_trace",
                    )
                )
        if settle is not None and settle.object_pose is not None:
            part = next(iter(observation.gripper_open_qpos), "")
            retained = gripper_holding(
                settle, observation, part, object_id=case.object_id
            )
            min_height = minimum_height_above_initial_support(settle, case)
            initial = torch.as_tensor(
                case.case_parameters["object_initial_pose"],
                dtype=settle.object_pose.dtype,
                device=settle.object_pose.device,
            )
            if min_height is not None:
                batches.append(
                    stage_evidence_batch(
                        valid_mask=trace_validity(settle, observation=observation),
                        stage_id="settled",
                        window="terminal_settle",
                        measurements={
                            "lift_delta_m": (
                                settle.object_pose[-1, :, 2, 3] - initial[:, 2, 3]
                            ),
                            "min_height_above_support_m": min_height,
                            "return_rotation_error_rad": torch.linalg.vector_norm(
                                pose_error(settle.object_pose[-1], initial)[1], dim=-1
                            ),
                        },
                        method="terminal_object_pose_trace",
                    )
                )
                if retained is not None:
                    batches.append(
                        stage_evidence_batch(
                            valid_mask=trace_validity(
                                settle, observation=observation, contact_parts=(part,)
                            ),
                            stage_id="held",
                            window="terminal_settle",
                            measurements={
                                "object_retained": retained,
                                "min_height_above_support_m": min_height,
                            },
                            method="target_finger_contacts_and_state",
                            source="contact_sensor",
                        )
                    )
        evidence = (
            merge_stage_evidence_batches(*batches)
            if batches
            else tuple({} for _ in range(case.batch_size))
        )
        return evaluate_skill_stage_batch("pour", evidence)


class _AxisAlignEvaluator:
    """Evaluate grasp proxy, aligned object axis, and terminal retention."""

    def evaluate(
        self,
        case: BenchmarkCase,
        observation: ExecutionObservation,
        motion_outcomes: tuple[CaseOutcome, ...],
    ) -> tuple[PhysicalEvaluation, ...]:
        del motion_outcomes
        actuation = replay_trace(observation, "axis_align_actuation")
        grasp = replay_trace(observation, "axis_align_grasp")
        settle = replay_trace(observation, "axis_align_settle")
        if actuation is None or actuation.object_pose is None:
            return evaluate_skill_stage_batch(
                "axis_align", tuple({} for _ in range(case.batch_size))
            )
        poses = actuation.object_pose
        internal = torch.as_tensor(
            case.case_parameters["internal_axis"],
            dtype=poses.dtype,
            device=poses.device,
        )
        target = torch.as_tensor(
            case.case_parameters["target_axis"],
            dtype=poses.dtype,
            device=poses.device,
        )
        final_axis = torch.nn.functional.normalize(
            poses[-1, :, :3, :3] @ internal, dim=-1
        )
        aligned_error = torch.arccos(torch.clamp(final_axis @ target, -1.0, 1.0))
        actuation_height = minimum_height_above_initial_support(actuation, case)
        if actuation_height is None:
            return evaluate_skill_stage_batch(
                "axis_align", tuple({} for _ in range(case.batch_size))
            )
        initial = torch.as_tensor(
            case.case_parameters["object_initial_pose"],
            dtype=poses.dtype,
            device=poses.device,
        )
        part = next(iter(observation.gripper_open_qpos), "")
        batches: list[Sequence[Mapping[str, StageEvidence]]] = []
        if grasp is not None:
            established = gripper_holding(
                grasp, observation, part, object_id=case.object_id
            )
            if established is not None:
                batches.append(
                    stage_evidence_batch(
                        valid_mask=trace_validity(
                            grasp, observation=observation, contact_parts=(part,)
                        ),
                        stage_id="grasped",
                        window="grasp_end",
                        measurements={"grasp_established": established},
                        method="target_finger_contacts_and_state",
                        source="contact_sensor",
                    )
                )
        batches.append(
            stage_evidence_batch(
                valid_mask=trace_validity(actuation, observation=observation),
                stage_id="aligned",
                window="actuation_end",
                measurements={
                    "axis_angle_error_rad": aligned_error,
                    "lift_delta_m": poses[-1, :, 2, 3] - initial[:, 2, 3],
                    "min_height_above_support_m": actuation_height,
                },
                method="object_pose_trace",
            ),
        )
        if settle is not None:
            min_height = minimum_height_above_initial_support(settle, case)
            part = next(iter(observation.gripper_open_qpos), "")
            retained = gripper_holding(
                settle, observation, part, object_id=case.object_id
            )
            if settle.object_pose is not None and min_height is not None:
                final_pose = settle.object_pose[-1]
                final_axis = torch.nn.functional.normalize(
                    final_pose[:, :3, :3] @ internal, dim=-1
                )
                terminal_error = torch.arccos(
                    torch.clamp(final_axis @ target, -1.0, 1.0)
                )
                settle_initial = initial.to(
                    device=final_pose.device, dtype=final_pose.dtype
                )
                batches.append(
                    stage_evidence_batch(
                        valid_mask=trace_validity(settle, observation=observation),
                        stage_id="settled",
                        window="terminal_settle",
                        measurements={
                            "axis_angle_error_rad": terminal_error,
                            "lift_delta_m": (
                                final_pose[:, 2, 3] - settle_initial[:, 2, 3]
                            ),
                            "min_height_above_support_m": min_height,
                        },
                        method="terminal_object_pose_trace",
                    )
                )
                if retained is not None:
                    batches.append(
                        stage_evidence_batch(
                            valid_mask=trace_validity(
                                settle, observation=observation, contact_parts=(part,)
                            ),
                            stage_id="held",
                            window="terminal_settle",
                            measurements={
                                "object_retained": retained,
                                "min_height_above_support_m": min_height,
                            },
                            method="target_finger_contacts_and_state",
                            source="contact_sensor",
                        )
                    )
        return evaluate_skill_stage_batch(
            "axis_align", merge_stage_evidence_batches(*batches)
        )


def _unit_vector(value: object, *, name: str, default: Sequence[float]) -> list[float]:
    """Resolve a non-zero 3-vector and normalize it."""
    vector = float_vector(value, name=name, length=3, default=default)
    norm = math.sqrt(sum(item * item for item in vector))
    if norm <= 1.0e-6:
        raise ValueError(f"{name} must be non-zero.")
    return [item / norm for item in vector]


def _object_semantics(
    handle: AtomicObjectHandle, affordance: Affordance
) -> ObjectSemantics:
    """Return benchmark semantics bound to one configured rigid object."""
    return ObjectSemantics(
        affordance=affordance,
        geometry={},
        properties={"benchmark_object_id": handle.object_id},
        label=handle.object_id,
        entity_id=handle.entity.uid,
    )


def _primary_control_parts(scenario: "AtomicSkillScenario", skill: str) -> dict:
    """Bind the scenario arm and gripper to a single-arm skill slot."""
    if scenario.end_effector_part is None:
        raise RuntimeError(f"{skill} requires a configured end-effector control part.")
    return {
        "primary": {
            "motion": scenario.control_part,
            "grasp": scenario.end_effector_part,
        }
    }


def _translate(pose: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Translate world poses by a broadcastable world-frame offset."""
    translated = pose.clone()
    translated[..., :3, 3] += offset
    return translated


def _settle_object_pose(
    scenario: "AtomicSkillScenario",
    handle: AtomicObjectHandle,
    config: Mapping[str, object],
    *,
    seed: int,
    stream: int,
) -> tuple[torch.Tensor, int]:
    """Install the configured object pose and return it after gravity settles."""
    settle_steps = config.get(
        "pre_action_settle_steps", handle.config.get("settle_steps", 2)
    )
    if type(settle_steps) is not int or settle_steps < 0:
        raise ValueError("pre_action_settle_steps must be a non-negative integer.")
    pose = scenario.randomize_object_pose(
        handle,
        config,
        seed=seed,
        stream=stream,
        settle_steps=settle_steps,
    )
    return pose, settle_steps


def _set_pre_pick_start(
    scenario: "AtomicSkillScenario",
    object_pose: torch.Tensor,
    config: Mapping[str, object],
    *,
    skill: str,
) -> None:
    """Start above the object with the gripper open, as the PickUp cases do."""
    arm_start = scenario.robot.get_qpos(name=scenario.control_part)
    ready_pose = scenario.robot.compute_fk(
        arm_start, name=scenario.control_part, to_matrix=True
    )
    pre_pick_pose = _pre_pick_pose(
        ready_pose,
        object_pose,
        config,
        root_pose=(
            scenario.robot.get_local_pose(to_matrix=True)
            if config.get("pre_pick_orientation") == "base_radial"
            else None
        ),
    )
    pre_pick_qpos = scenario.solve_reference_qpos(arm_start, pre_pick_pose[:, None])[
        :, 0
    ]
    scenario.set_robot_start(pre_pick_qpos, open_gripper=True)


def _fixed_grasp(
    object_pose: torch.Tensor,
    config: Mapping[str, object],
    *,
    seed: int,
    stream: int,
) -> torch.Tensor:
    """Return the configured fixed-rotation grasp at the object origin."""
    rotation = torch.tensor(
        config.get("grasp_rotation", TOP_DOWN_ROTATION),
        dtype=object_pose.dtype,
        device=object_pose.device,
    )
    if rotation.shape != (3, 3):
        raise ValueError("grasp_rotation must be a 3x3 matrix.")
    grasp = object_pose[:1].clone()
    grasp[:, :3, :3] = rotation
    grasp[:, :3, 3] += randomized_vector_batch(
        float_vector(
            config.get("grasp_offset_m"),
            name="grasp_offset_m",
            length=3,
            default=(0.0, 0.0, 0.0),
        ),
        config,
        jitter_name="grasp_offset_jitter_m",
        seed=seed,
        stream=stream,
        batch_size=1,
        dtype=grasp.dtype,
        device=grasp.device,
    )
    return grasp


def _grasp_source(config: Mapping[str, object]) -> str:
    """Validate the configured grasp source."""
    source = str(config.get("grasp_source", "antipodal"))
    if source not in {"antipodal", "fixed"}:
        raise ValueError("grasp_source must be 'antipodal' or 'fixed'.")
    return source


def _grasp_parameters(config: Mapping[str, object]) -> dict[str, object]:
    """Return the antipodal sampling settings recorded with a case."""
    parameters = {
        "grasp_source": _grasp_source(config),
        "grasp_sample_count": int(config.get("grasp_sample_count", 10_000)),
        "grasp_max_candidates": int(config.get("grasp_max_candidates", 128)),
        "grasp_alignment_max_angle_deg": float(
            config.get("grasp_alignment_max_angle_deg", 10.0)
        ),
    }

    if "grasp_filter_before_ranking" in config:
        value = config["grasp_filter_before_ranking"]
        if type(value) is not bool:
            raise TypeError("grasp_filter_before_ranking must be boolean.")
        if value and parameters["grasp_source"] != "antipodal":
            raise ValueError("Early grasp filtering requires antipodal grasps.")
        parameters["grasp_filter_before_ranking"] = value
    return parameters


def _articulation_target(
    config: Mapping[str, object], skill: str
) -> tuple[str, str, str]:
    """Return the configured articulation, link and joint identifiers."""
    values = []
    for key in ("articulation", "target_link", "target_joint"):
        value = config.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{skill} cases must define a non-empty {key}.")
        values.append(value)
    return values[0], values[1], values[2]


def _case_identity(
    track: TrackCfg,
    skill_id: str,
    config: Mapping[str, object],
    *,
    seed: int,
    batch_size: int,
) -> str:
    """Return the Atomic Skill case id for one configured case."""
    return atomic_case_id(
        track.id,
        skill_id,
        case_name(config),
        batch_size=batch_size,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# OpenDoor
# ---------------------------------------------------------------------------


def _door_approach_direction_local(affordance: OpenDoorAffordance) -> torch.Tensor:
    """Mirror OpenDoor: approach against the positive hinge-opening tangent."""
    vertices = affordance.mesh_vertices.to(dtype=torch.float32)
    axis = affordance.rotation_axis.to(device=vertices.device, dtype=torch.float32)
    axis = axis / torch.linalg.vector_norm(axis)
    origin = torch.as_tensor(
        affordance.axis_origin, dtype=torch.float32, device=vertices.device
    )
    handle_center = vertices.mean(dim=0)
    radial = handle_center - origin
    radial = radial - torch.dot(radial, axis) * axis
    if torch.linalg.vector_norm(radial) <= 1.0e-6:
        raise ValueError("Door-handle center must not lie on the resolved hinge axis.")
    tangent = torch.linalg.cross(axis, radial)
    tangent = tangent / torch.linalg.vector_norm(tangent)
    return -affordance.opening_direction * tangent


def _door_opened_poses(
    link_pose: torch.Tensor,
    grasp_pose: torch.Tensor,
    rotation_axis: torch.Tensor,
    axis_origin: Sequence[float],
    hinge_rotation: torch.Tensor,
    waypoint_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror OpenDoor: rotate the handle about the hinge and carry the grasp."""
    fractions = torch.linspace(
        1.0 / waypoint_count,
        1.0,
        waypoint_count,
        dtype=link_pose.dtype,
        device=link_pose.device,
    )
    angles = (
        hinge_rotation.to(device=link_pose.device, dtype=link_pose.dtype)[:, None]
        * fractions[None]
    )
    return rotate_rigid_grasp(link_pose, grasp_pose, rotation_axis, axis_origin, angles)


def _door_poses(
    link_pose: torch.Tensor,
    grasp_pose: torch.Tensor,
    affordance: OpenDoorAffordance,
    hinge_rotation: torch.Tensor,
    options: OpenDoorOptions,
) -> torch.Tensor:
    """Return approach, grasp, every opening keyframe and retract poses."""
    approach_local = _door_approach_direction_local(affordance).to(
        device=link_pose.device
    )
    approach = pre_grasp_pose(grasp_pose, options.approach_distance)
    opened_link, opened_eef = _door_opened_poses(
        link_pose,
        grasp_pose,
        affordance.rotation_axis,
        affordance.axis_origin,
        hinge_rotation,
        options.door_waypoint_count,
    )
    rotated_approach = torch.matmul(opened_link[:, -1, :3, :3], approach_local)
    retract = _translate(
        opened_eef[:, -1], -rotated_approach * options.retract_distance
    )
    return torch.cat(
        (approach[:, None], grasp_pose[:, None], opened_eef, retract[:, None]), dim=1
    )


def _door_screening_poses(poses: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Keep approach, grasp, the arc midpoint and end, and retract for screening.

    The full keyframe chain is still solved once for the selected grasp.
    """
    arc_count = poses.shape[1] - 3
    indices = (0, 1, 2 + arc_count // 2, 2 + arc_count - 1, poses.shape[1] - 1)
    return tuple(poses[:, index] for index in indices)


def _door_affordance(case: BenchmarkCase, device: torch.device) -> OpenDoorAffordance:
    """Rebuild the frozen handle and hinge semantics of one OpenDoor case."""
    parameters = case.case_parameters
    limits = parameters["joint_limits"]
    return OpenDoorAffordance(
        mesh_vertices=torch.tensor(
            parameters["mesh_vertices"], dtype=torch.float32, device=device
        ),
        mesh_triangles=torch.tensor(
            parameters["mesh_triangles"], dtype=torch.long, device=device
        ),
        rotation_axis=torch.tensor(
            parameters["rotation_axis"], dtype=torch.float32, device=device
        ),
        axis_origin=tuple(parameters["axis_origin"]),
        joint_name=str(parameters["target_joint"]),
        joint_limits=None if limits is None else (float(limits[0]), float(limits[1])),
        opening_direction=int(parameters["opening_direction"]),
    )


class _OpenDoorCases(AtomicSkillCaseProvider):
    """Grasp a door handle, rotate the door about its hinge, and let go."""

    skill_id = "open_door"
    requires_gripper = True

    def generate_case(
        self,
        scenario: "AtomicSkillScenario",
        suite: SuiteCfg,
        track: TrackCfg,
        config: Mapping[str, object],
        *,
        seed: int,
        batch_size: int,
    ) -> BenchmarkCase:
        articulation_id, target_link, target_joint = _articulation_target(
            config, "OpenDoor"
        )
        handle = scenario.activate_articulation(articulation_id)
        scenario.validate_articulation_target(
            handle,
            target_link=target_link,
            target_joint=target_joint,
            joint_type="revolute",
        )
        scenario.restore_base_robot()
        articulation_initial_pose = scenario.randomize_articulation_pose(
            handle, config, seed=seed, stream=62
        )
        scenario.randomize_robot_start(config, seed=seed, stream=61)
        start_qpos, full_start_qpos = snapshot_case_qpos(
            scenario.robot, scenario.control_part
        )
        articulation_initial_qpos = handle.entity.get_qpos().clone()
        opening_direction = int(config.get("opening_direction", 1))
        affordance = OpenDoorAffordance.from_articulation(
            handle.entity,
            target_link,
            hinge_joint_name=target_joint,
            opening_direction=opening_direction,
        )
        if affordance.joint_limits is None:
            raise ValueError(f"Hinge {target_joint!r} must expose position limits.")
        lower, upper = affordance.joint_limits
        closed = lower if opening_direction > 0 else upper
        open_angle = float(config.get("open_angle_rad", math.radians(60.0)))
        open_fraction = open_angle / (upper - lower)
        if not 0.0 < open_fraction <= 1.0:
            raise ValueError(
                f"open_angle_rad must lie in (0, {upper - lower:.4f}] for "
                f"hinge {target_joint!r}."
            )
        target_position = closed + opening_direction * open_angle
        hinge_index = handle.entity.joint_names.index(target_joint)
        hinge_position = articulation_initial_qpos[:, hinge_index].to(
            device=start_qpos.device, dtype=torch.float32
        )
        hinge_rotation = target_position - hinge_position
        if not bool((hinge_rotation * opening_direction > 1.0e-4).all().item()):
            raise ValueError(
                "OpenDoor cases must start with the hinge short of the target."
            )

        options = OpenDoorOptions(
            hand_interp_steps=int(config.get("hand_interp_steps", 12)),
            door_waypoint_count=int(config.get("door_waypoint_count", 20)),
            approach_distance=float(config.get("approach_distance_m", 0.1)),
            retract_distance=float(config.get("retract_distance_m", 0.1)),
            approach_ik_seeds=config.get("approach_ik_seeds", 0),
        )
        link_pose = handle.link_pose(target_link).to(device=start_qpos.device)
        mesh_vertices = affordance.mesh_vertices.to(
            device=link_pose.device, dtype=torch.float32
        )
        mesh_triangles = affordance.mesh_triangles.to(
            device=link_pose.device, dtype=torch.long
        )
        approach_local = _door_approach_direction_local(affordance).to(
            device=link_pose.device
        )
        grasp = _grasp_parameters(config)
        grasp_pose = scenario.screen_articulation_grasp(
            mesh_vertices=mesh_vertices,
            mesh_triangles=mesh_triangles,
            target_pose=link_pose,
            approach_direction=torch.matmul(link_pose[:, :3, :3], approach_local),
            start_qpos=start_qpos,
            seed=seed,
            n_sample=int(grasp["grasp_sample_count"]),
            max_candidates=int(grasp["grasp_max_candidates"]),
            alignment_max_angle_deg=float(grasp["grasp_alignment_max_angle_deg"]),
            **(
                {"handle_grasp_poses": config["handle_grasp_poses"]}
                if "handle_grasp_poses" in config
                else {}
            ),
            waypoint_poses=lambda pose: _door_screening_poses(
                _door_poses(link_pose, pose, affordance, hinge_rotation, options)
            ),
        )
        targets = _door_poses(
            link_pose, grasp_pose, affordance, hinge_rotation, options
        )
        references = scenario.solve_reference_qpos(start_qpos, targets)
        limits = affordance.joint_limits
        return BenchmarkCase(
            suite_version=suite.suite_version,
            track=track.id,
            scenario_id=self.skill_id,
            case_id=_case_identity(
                track, self.skill_id, config, seed=seed, batch_size=batch_size
            ),
            seed=seed,
            batch_size=batch_size,
            num_waypoints=targets.shape[1],
            path_shape="approach_grasp_open_retract",
            start_state_bin="pre_action",
            start_qpos=start_qpos,
            target_waypoints=targets,
            reference_qpos=references,
            robot_id=suite.robot.id,
            skill_id=self.skill_id,
            object_id=articulation_id,
            task_difficulty=difficulty(config),
            primary_success="physical_skill_success",
            full_start_qpos=full_start_qpos,
            case_parameters={
                "sample_count": int(config.get("sample_count", 240)),
                "door_target_pose": link_pose.detach().cpu().tolist(),
                "grasp_pose": grasp_pose.detach().cpu().tolist(),
                "mesh_vertices": mesh_vertices.detach().cpu().tolist(),
                "mesh_triangles": mesh_triangles.detach().cpu().tolist(),
                "rotation_axis": affordance.rotation_axis.detach().cpu().tolist(),
                "axis_origin": list(affordance.axis_origin),
                "joint_limits": [float(limits[0]), float(limits[1])],
                "opening_direction": opening_direction,
                **grasp,
                "hand_interp_steps": options.hand_interp_steps,
                "door_waypoint_count": options.door_waypoint_count,
                "approach_distance_m": options.approach_distance,
                "retract_distance_m": options.retract_distance,
                "approach_ik_seeds": options.approach_ik_seeds,
                "open_angle_rad": open_angle,
                "open_fraction": open_fraction,
                "target_joint_position": target_position,
                "articulation_initial_pose": articulation_initial_pose.detach()
                .cpu()
                .tolist(),
                "articulation_translation_offsets_m": (
                    articulation_initial_pose[:, :3, 3]
                    - handle.initial_pose[:, :3, 3].to(
                        device=articulation_initial_pose.device,
                        dtype=articulation_initial_pose.dtype,
                    )
                )
                .detach()
                .cpu()
                .tolist(),
                "articulation_initial_qpos": articulation_initial_qpos.detach()
                .cpu()
                .tolist(),
                "articulation_entity_id": handle.entity.uid,
                "hinge_joint_index": hinge_index,
                "target_link": target_link,
                "target_joint": target_joint,
                "target_entity_id": f"{handle.entity.uid}:{target_link}",
                "effect_joint_sign": float(opening_direction),
                "randomization": randomization_parameters(config, seed=seed),
                "difficulty_factors": dict(config.get("difficulty_factors", {})),
            },
        )

    def build_invocation(
        self,
        scenario: "AtomicSkillScenario",
        case: BenchmarkCase,
        adapter: "PlannerAdapter",
    ) -> SkillInvocation:
        del adapter
        device = scenario.robot.device
        semantics = ObjectSemantics(
            affordance=_door_affordance(case, device),
            geometry={},
            entity_id=str(case.case_parameters["target_entity_id"]),
            label="door_handle",
        )
        return scenario.require_engine().make_invocation(
            self.skill_id,
            OpenDoorGoal(
                semantics,
                case_pose(case, "door_target_pose", device=device),
                open_fraction=float(case.case_parameters["open_fraction"]),
            ),
            control_parts=_primary_control_parts(scenario, "OpenDoor"),
            motion_policy=benchmark_motion_policy(
                self.skill_id, int(case.case_parameters["sample_count"])
            ),
            skill_options=OpenDoorOptions(
                hand_interp_steps=int(case.case_parameters["hand_interp_steps"]),
                door_waypoint_count=int(case.case_parameters["door_waypoint_count"]),
                approach_distance=float(case.case_parameters["approach_distance_m"]),
                retract_distance=float(case.case_parameters["retract_distance_m"]),
                approach_ik_seeds=case.case_parameters.get("approach_ik_seeds", 0),
            ),
        )

    def initial_scene(
        self, scenario: "AtomicSkillScenario", case: BenchmarkCase
    ) -> SceneSnapshot:
        """Observe the frozen hinge angle that OpenDoor plans its rotation from."""
        qpos = torch.tensor(
            case.case_parameters["articulation_initial_qpos"],
            dtype=torch.float32,
            device=scenario.robot.device,
        )
        index = int(case.case_parameters["hinge_joint_index"])
        return SceneSnapshot(
            timestamp=0.0,
            version=0,
            articulation_joints={
                (
                    str(case.case_parameters["articulation_entity_id"]),
                    str(case.case_parameters["target_joint"]),
                ): ObservedArticulationJointState(qpos[:, index : index + 1])
            },
        )

    def frozen_grasps(
        self, scenario: "AtomicSkillScenario", case: BenchmarkCase
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Make OpenDoor sample the manifest handle grasp."""
        if scenario.end_effector_part is None:
            raise RuntimeError("OpenDoor requires a configured end-effector part.")
        device = torch.device("cpu")
        return {
            scenario.end_effector_part: (
                case_pose(case, "door_target_pose", device=device),
                case_pose(case, "grasp_pose", device=device),
            )
        }

    def articulation_effect_segment(self, case: BenchmarkCase) -> str:
        """Select the opening segment for hinge-displacement diagnostics."""
        del case
        return "open"

    def replay_observation_windows(
        self, compiled: CompiledTrajectory, case: BenchmarkCase
    ) -> tuple[ReplayObservationWindow, ...]:
        """Collect hinge actuation and gripper release samples."""
        del case
        actuation = compiled.segment(0, "open")
        release = compiled.segment(0, "release")
        close = compiled.segment(0, "close")
        return (
            ReplayObservationWindow(
                "door_grasp",
                close.start,
                close.stop,
                frozenset({"gripper_contact", "gripper_qpos"}),
            ),
            ReplayObservationWindow(
                "door_actuation",
                actuation.start,
                actuation.stop,
                frozenset({"articulation_joint"}),
            ),
            ReplayObservationWindow(
                "door_release",
                release.start,
                release.stop,
                frozenset({"gripper_qpos"}),
            ),
        )

    def physical_evaluator(self) -> _OpenDoorEvaluator:
        """Return the v1 OpenDoor evaluator."""
        return _OpenDoorEvaluator()


# ---------------------------------------------------------------------------
# Pour
# ---------------------------------------------------------------------------


def _pour_poses(
    object_pose: torch.Tensor,
    grasp_pose: torch.Tensor,
    *,
    pre_grasp_distance: float,
    lift_height: float,
    internal_axis: torch.Tensor,
    rotate_angle: float,
) -> torch.Tensor:
    """Return PickUp poses, the poured pose and the return to the lift pose."""
    pre_grasp = pre_grasp_pose(grasp_pose, pre_grasp_distance)
    lift = grasp_pose.clone()
    lift[:, 2, 3] += lift_height
    object_to_eef = torch.bmm(pose_inv(object_pose), grasp_pose)
    lifted_object = torch.bmm(lift, pose_inv(object_to_eef))
    world_axis = torch.matmul(lifted_object[:, :3, :3], internal_axis)
    rotation = axis_angle_to_rotation_matrix(world_axis * rotate_angle)
    poured_object = lifted_object.clone()
    poured_object[:, :3, :3] = torch.bmm(rotation, lifted_object[:, :3, :3])
    poured = torch.bmm(poured_object, object_to_eef)
    return torch.stack((pre_grasp, grasp_pose, lift, poured, lift), dim=1)


def _yaw_following_approach(
    approach: torch.Tensor, object_pose: torch.Tensor
) -> torch.Tensor:
    """Rotate a world approach by each object's yaw, folded onto its nearest face.

    A box repeats every quarter turn about world Z, so the yaw offset is folded
    into [-45, 45) degrees before rotating the configured direction. Parallel
    flat pads then close along a face normal for every sampled yaw.

    Args:
        approach: Configured world approach direction with shape ``(3,)``.
        object_pose: Settled object poses with shape ``(B, 4, 4)``.

    Returns:
        Per-row world approach directions with shape ``(B, 3)``.
    """
    folded = folded_object_yaw(object_pose)
    cos, sin = torch.cos(folded), torch.sin(folded)
    return torch.stack(
        (
            cos * approach[0] - sin * approach[1],
            sin * approach[0] + cos * approach[1],
            approach[2].expand_as(cos),
        ),
        dim=1,
    )


def _pour_approach_candidates(
    config: Mapping[str, object],
) -> tuple[tuple[float, int], ...] | None:
    """Validate explicit yaw choices and a total per-row grasp-screen budget."""
    if "grasp_approach_candidates" not in config:
        return None
    values = config["grasp_approach_candidates"]
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("grasp_approach_candidates must be a non-empty list.")
    if _grasp_source(config) != "antipodal":
        raise ValueError("Approach choices require antipodal grasps.")
    result = []
    for value in values:
        if not isinstance(value, Mapping) or set(value) != {
            "yaw_offset_rad",
            "max_candidates",
        }:
            raise ValueError(
                "Each approach choice needs yaw_offset_rad and max_candidates."
            )
        angle, count = value["yaw_offset_rad"], value["max_candidates"]
        if (
            type(angle) not in (int, float)
            or not math.isfinite(angle)
            or not -math.pi < angle <= math.pi
        ):
            raise ValueError("Approach yaw must be finite and in (-pi, pi].")
        if type(count) is not int or count < 1:
            raise ValueError(
                "Approach candidate allocations must be positive integers."
            )
        result.append((float(angle), count))
    total = config.get("grasp_max_candidates", 128)
    if type(total) is not int or total < 1 or sum(count for _, count in result) > total:
        raise ValueError("Approach allocations exceed grasp_max_candidates.")
    if result[0][0] != 0 or len({angle for angle, _ in result}) != len(result):
        raise ValueError("Approach yaw choices must be unique and start at zero.")
    return tuple(result)


def _select_pour_approach_grasp(
    scenario: "AtomicSkillScenario",
    handle: "AtomicObjectHandle",
    object_pose: torch.Tensor,
    base_approach: torch.Tensor,
    start_qpos: torch.Tensor,
    candidates: tuple[tuple[float, int], ...],
    *,
    grasp_parameters: Mapping[str, object],
    build_poses: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Choose an independent oblique azimuth before any evaluated planning.

    Rotation about world Z retains the configured elevation. ``base_approach``
    is one world direction ``(3,)`` or one per row ``(B, 3)``, as produced by
    yaw-following approaches; each row rotates its own direction. Each row
    visits choices in order and freezes its first complete reference chain.
    Allocation sums are bounded by the original per-row candidate budget.
    """
    batch = len(object_pose)
    selected = torch.eye(4, device=object_pose.device, dtype=object_pose.dtype).repeat(
        batch, 1, 1
    )
    selected_directions = base_approach.expand(batch, -1).clone()
    found = torch.zeros(batch, device=object_pose.device, dtype=torch.bool)
    rows: list[dict[str, object]] = [
        {"env_index": row, "selected_yaw_offset_rad": None, "rejected": []}
        for row in range(batch)
    ]
    for angle, allocation in candidates:
        c, s = math.cos(angle), math.sin(angle)
        rotation = object_pose.new_tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        candidate_direction = base_approach @ rotation.T
        candidate_direction = candidate_direction / candidate_direction.norm(
            dim=-1, keepdim=True
        )
        directions = torch.where(
            found[:, None], selected_directions, candidate_direction.expand(batch, -1)
        )
        pools = scenario._ranked_antipodal_grasp_pools(
            handle,
            object_pose,
            directions,
            seed=seed,
            n_sample=int(grasp_parameters["grasp_sample_count"]),
            max_candidates=allocation,
            alignment_max_angle_deg=float(
                grasp_parameters["grasp_alignment_max_angle_deg"]
            ),
            filter_alignment_before_ranking=grasp_parameters.get(
                "grasp_filter_before_ranking", False
            ),
            allow_empty=True,
        )

        def waypoint_poses(grasp: torch.Tensor) -> Sequence[torch.Tensor]:
            return build_poses(object_pose, grasp).unbind(dim=1)

        previous_found = found
        selected, found = scenario._screen_antipodal_grasp_rows(
            pools,
            directions,
            start_qpos,
            alignment_max_angle_deg=float(
                grasp_parameters["grasp_alignment_max_angle_deg"]
            ),
            waypoint_poses=waypoint_poses,
            initial_selection=selected,
            initial_found=found,
        )
        accepted = found & ~previous_found
        selected_directions = torch.where(
            accepted[:, None], directions, selected_directions
        )
        for row, (already, solved) in enumerate(
            zip(previous_found.tolist(), found.tolist())
        ):
            if already:
                continue
            if solved:
                rows[row]["selected_yaw_offset_rad"] = angle
            else:
                rows[row]["rejected"].append(
                    {
                        "yaw_offset_rad": angle,
                        "allocated_candidates": allocation,
                        "available_candidates": len(pools[row]),
                        "result": "unresolved_search",
                    }
                )
        if bool(found.all().item()):
            break
    if not bool(found.all().item()):
        failed = torch.nonzero(~found, as_tuple=False).flatten().cpu().tolist()
        raise _AntipodalGraspSearchError(
            f"Pour environment rows {failed} have no independently reachable "
            f"approach realisation under {list(candidates)}: {[rows[row] for row in failed]}"
        )
    return (
        selected,
        selected_directions,
        {
            "kind": "ordered_oblique_azimuth_then_grasp",
            "nominal_direction": base_approach.detach().cpu().tolist(),
            "choices": [
                {"yaw_offset_rad": a, "max_candidates": n} for a, n in candidates
            ],
            "total_candidate_allocation": sum(n for _, n in candidates),
            "rows": rows,
        },
    )


class _PourCases(AtomicSkillCaseProvider):
    """Pick up an object, rotate it about its own axis, and rotate it back."""

    skill_id = "pour"
    requires_gripper = True

    def generate_case(
        self,
        scenario: "AtomicSkillScenario",
        suite: SuiteCfg,
        track: TrackCfg,
        config: Mapping[str, object],
        *,
        seed: int,
        batch_size: int,
    ) -> BenchmarkCase:
        object_id = config.get("object")
        if not isinstance(object_id, str) or not object_id:
            raise ValueError("Pour cases must reference a non-empty object id.")
        approach_candidates = _pour_approach_candidates(config)
        handle = scenario.activate_object(object_id)
        scenario.restore_base_robot()
        object_pose, settle_steps = _settle_object_pose(
            scenario, handle, config, seed=seed, stream=401
        )
        device = object_pose.device
        approach = torch.tensor(
            _unit_vector(
                config.get("approach_direction"),
                name="approach_direction",
                default=(-0.7071, 0.0, -0.7071),
            ),
            dtype=torch.float32,
            device=device,
        )
        follow_yaw = config.get("approach_follows_object_yaw", False)
        if type(follow_yaw) is not bool:
            raise TypeError("approach_follows_object_yaw must be a bool.")
        if follow_yaw:
            approach = _yaw_following_approach(approach, object_pose)
        internal_axis = torch.tensor(
            _unit_vector(
                config.get("internal_axis"),
                name="internal_axis",
                default=(1.0, 0.0, 0.0),
            ),
            dtype=torch.float32,
            device=device,
        )
        rotate_angle = float(config.get("rotate_angle_rad", math.pi / 4.0))
        if not math.isfinite(rotate_angle) or abs(rotate_angle) <= 1.0e-4:
            raise ValueError("rotate_angle_rad must be finite and non-zero.")
        pre_grasp_distance = float(config.get("pre_grasp_distance_m", 0.15))
        lift_height = float(config.get("lift_height_m", 0.16))

        def poses(
            pose_object: torch.Tensor,
            grasp: torch.Tensor,
        ) -> torch.Tensor:
            return _pour_poses(
                pose_object,
                grasp,
                pre_grasp_distance=pre_grasp_distance,
                lift_height=lift_height,
                internal_axis=internal_axis,
                rotate_angle=rotate_angle,
            )

        screen_start = scenario.robot.get_qpos(name=scenario.control_part).clone()
        grasp = _grasp_parameters(config)
        approach_realisation = None
        if approach_candidates is not None:
            grasp_pose, approach, approach_realisation = _select_pour_approach_grasp(
                scenario,
                handle,
                object_pose,
                approach,
                screen_start,
                approach_candidates,
                grasp_parameters=grasp,
                build_poses=poses,
                seed=seed,
            )
        elif grasp["grasp_source"] == "antipodal":
            grasp_pose = scenario.screen_antipodal_grasp(
                handle,
                object_pose,
                approach,
                seed=seed,
                start_qpos=screen_start,
                n_sample=int(grasp["grasp_sample_count"]),
                max_candidates=int(grasp["grasp_max_candidates"]),
                alignment_max_angle_deg=float(grasp["grasp_alignment_max_angle_deg"]),
                **(
                    {"filter_alignment_before_ranking": True}
                    if grasp.get("grasp_filter_before_ranking", False)
                    else {}
                ),
                waypoint_poses=lambda pose: poses(object_pose, pose).unbind(dim=1),
            )
        else:
            grasp_pose = _fixed_grasp(object_pose, config, seed=seed, stream=402)
            object_to_eef = torch.bmm(pose_inv(object_pose[:1]), grasp_pose)
            grasp_pose = torch.bmm(
                object_pose, object_to_eef.expand(batch_size, -1, -1)
            )
        targets = poses(object_pose, grasp_pose)
        pre_pick_qpos = scenario.solve_reference_qpos(screen_start, targets[:, :1])[
            :, 0
        ]
        scenario.set_robot_start(pre_pick_qpos, open_gripper=True)
        start_qpos, full_start_qpos = snapshot_case_qpos(
            scenario.robot, scenario.control_part
        )
        references = scenario.solve_reference_qpos(start_qpos, targets)
        return BenchmarkCase(
            suite_version=suite.suite_version,
            track=track.id,
            scenario_id=self.skill_id,
            case_id=_case_identity(
                track, self.skill_id, config, seed=seed, batch_size=batch_size
            ),
            seed=seed,
            batch_size=batch_size,
            num_waypoints=targets.shape[1],
            path_shape="pick_up_then_pour_and_return",
            start_state_bin="pre_pick",
            start_qpos=start_qpos,
            target_waypoints=targets,
            reference_qpos=references,
            robot_id=suite.robot.id,
            skill_id=self.skill_id,
            object_id=handle.object_id,
            task_difficulty=difficulty(config),
            primary_success="physical_skill_success",
            full_start_qpos=full_start_qpos,
            case_parameters={
                "sample_count": int(config.get("sample_count", 80)),
                "pick_sample_count": int(config.get("pick_sample_count", 120)),
                **grasp,
                "hand_interp_steps": int(config.get("hand_interp_steps", 12)),
                "approach_direction": approach.detach().cpu().tolist(),
                **(
                    {"approach_realisation": approach_realisation}
                    if approach_realisation is not None
                    else {}
                ),
                "pre_grasp_distance_m": pre_grasp_distance,
                "lift_height_m": lift_height,
                "pre_action_settle_steps": settle_steps,
                "object_initial_pose": object_pose.detach().cpu().tolist(),
                "grasp_pose": grasp_pose.detach().cpu().tolist(),
                "object_config": dict(handle.config),
                "rotate_angle_rad": rotate_angle,
                "object_rotation_axis": internal_axis.detach().cpu().tolist(),
                "object_rotation_sign": 1.0 if rotate_angle > 0.0 else -1.0,
                "randomization": randomization_parameters(config, seed=seed),
                "difficulty_factors": dict(config.get("difficulty_factors", {})),
            },
        )

    def prefix_invocations(
        self, scenario: "AtomicSkillScenario", case: BenchmarkCase
    ) -> tuple[SkillInvocation, ...]:
        """Acquire the object with the frozen grasp before pouring."""
        device = scenario.robot.device
        handle = scenario.object_handle(case.object_id)
        parameters = case.case_parameters
        semantics = _object_semantics(
            handle,
            AxisAlignAffordance(
                internal_axis=torch.tensor(
                    parameters["object_rotation_axis"],
                    dtype=torch.float32,
                    device=device,
                )
            ),
        )
        return (
            scenario.require_engine().make_invocation(
                "pick_up",
                GraspGoal(
                    semantics=semantics,
                    grasp_xpos=case_pose(case, "grasp_pose", device=device),
                    object_pose=case_pose(case, "object_initial_pose", device=device),
                ),
                control_parts=_primary_control_parts(scenario, "Pour"),
                motion_policy=MotionPolicy(
                    strategy="motion_gen",
                    sample_count=int(parameters["pick_sample_count"]),
                ),
                skill_options=PickUpOptions(
                    approach_direction=torch.tensor(
                        parameters["approach_direction"],
                        dtype=torch.float32,
                        device=device,
                    ),
                    pre_grasp_distance=float(parameters["pre_grasp_distance_m"]),
                    lift_height=float(parameters["lift_height_m"]),
                    hand_interp_steps=int(parameters["hand_interp_steps"]),
                ),
            ),
        )

    def build_invocation(
        self,
        scenario: "AtomicSkillScenario",
        case: BenchmarkCase,
        adapter: "PlannerAdapter",
    ) -> SkillInvocation:
        del adapter
        return scenario.require_engine().make_invocation(
            self.skill_id,
            PourGoal(
                reference_object_pose=_translate(
                    case_pose(
                        case, "object_initial_pose", device=scenario.robot.device
                    ),
                    torch.tensor(
                        [0.0, 0.0, float(case.case_parameters["lift_height_m"])],
                        device=scenario.robot.device,
                    ),
                )
            ),
            control_parts=_primary_control_parts(scenario, "Pour"),
            motion_policy=MotionPolicy(
                strategy="motion_gen",
                sample_count=int(case.case_parameters["sample_count"]),
            ),
            skill_options=PourOptions(
                rotate_angle=float(case.case_parameters["rotate_angle_rad"])
            ),
        )

    def lift_segment_start(self, compiled: CompiledTrajectory) -> int | None:
        """Return the prefix PickUp lift boundary."""
        return compiled.segment(0, "lift").start

    def object_rotation_segment(self, compiled: CompiledTrajectory) -> tuple[int, int]:
        """Measure the held object's rotation over the Pour segment."""
        segment = compiled.segment(1, "pour")
        return segment.start, segment.stop

    def replay_observation_windows(
        self, compiled: CompiledTrajectory, case: BenchmarkCase
    ) -> tuple[ReplayObservationWindow, ...]:
        """Collect pour motion plus terminal lift and retention evidence."""
        del case
        segment = compiled.segment(1, "pour")
        waypoint_count = compiled.trajectory.waypoint_count
        return (
            ReplayObservationWindow(
                "pour_actuation",
                segment.start,
                segment.stop,
                frozenset({"object_pose"}),
            ),
            ReplayObservationWindow(
                "pour_settle",
                waypoint_count,
                waypoint_count,
                frozenset({"gripper_contact", "object_pose", "gripper_qpos"}),
                include_settle=True,
            ),
        )

    def physical_evaluator(self) -> _PourEvaluator:
        """Return the v1 Pour evaluator."""
        return _PourEvaluator()


# ---------------------------------------------------------------------------
# AxisAlign
# ---------------------------------------------------------------------------

_UPRIGHT_HORIZONTAL_MAX_ABS_Z = 0.5
_UPRIGHT_TARGET_MIN_Z = math.cos(math.pi / 6.0)
_UPRIGHT_GRASP_PRE_ROTATION = math.pi / 4.0


def _axis_alignment_parameters(
    object_pose: torch.Tensor,
    internal_axis: torch.Tensor,
    target_axis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mirror AxisAlign: source/target axes and the shortest rotation."""
    device = object_pose.device
    internal = internal_axis.to(device=device, dtype=torch.float32)
    internal = internal / torch.linalg.vector_norm(internal)
    source = torch.nn.functional.normalize(
        torch.matmul(object_pose[:, :3, :3], internal), dim=1
    )
    target = torch.nn.functional.normalize(
        target_axis.to(device=device, dtype=torch.float32)
        .reshape(1, 3)
        .expand(object_pose.shape[0], -1),
        dim=1,
    )
    cross = torch.linalg.cross(source, target, dim=1)
    sin_angle = torch.linalg.vector_norm(cross, dim=1)
    cos_angle = torch.sum(source * target, dim=1).clamp(-1.0, 1.0)
    axis = cross / sin_angle.clamp_min(1.0e-8).unsqueeze(1)
    basis = torch.eye(3, dtype=torch.float32, device=device)
    reference = basis[torch.argmin(torch.abs(source), dim=1)]
    fallback_axis = torch.nn.functional.normalize(
        torch.linalg.cross(source, reference, dim=1), dim=1
    )
    # Match AxisAlign's upright half-turn even for an oblique horizontal axis.
    vertical = basis[2] - source[:, 2:3] * source
    fallback_axis = torch.where(
        torch.linalg.vector_norm(vertical, dim=1, keepdim=True) > 1.0e-3,
        torch.nn.functional.normalize(vertical, dim=1),
        fallback_axis,
    )
    degenerate = sin_angle <= 1.0e-6
    axis = torch.where(degenerate.unsqueeze(1), fallback_axis, axis)
    angle = torch.atan2(sin_angle, cos_angle)
    opposite = degenerate & (cos_angle < 0.0)
    angle = torch.where(opposite, torch.full_like(angle, torch.pi), angle)
    return source, target, axis, angle


def _upright_grasp_pre_rotation(
    source: torch.Tensor, target: torch.Tensor, rotation_axis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror AxisAlign's upright rows and their world-frame grasp pre-rotation.

    Args:
        source: World object axes with shape ``(B, 3)``.
        target: World target axes with shape ``(B, 3)``.
        rotation_axis: Shortest-arc alignment axes with shape ``(B, 3)``.

    Returns:
        The upright row mask ``(B,)`` and the 45-degree rotation opposite each
        row's alignment axis ``(B, 3, 3)``. Callers apply it to the TCP
        orientation, about the TCP origin, on upright rows only.
    """
    upright = (source[:, 2].abs() <= _UPRIGHT_HORIZONTAL_MAX_ABS_Z) & (
        target[:, 2] >= _UPRIGHT_TARGET_MIN_Z
    )
    rotation = axis_angle_to_rotation_matrix(
        -rotation_axis * _UPRIGHT_GRASP_PRE_ROTATION
    )
    return upright, rotation


def _upright_grasp_closure_rotation(
    source: torch.Tensor, target: torch.Tensor, rotation_axis: torch.Tensor
) -> torch.Tensor:
    """Return the TCP rotation each row's executed grasp closes with.

    Upright rows close at the pre-rotated grasp; other rows receive identity.
    """
    upright, rotation = _upright_grasp_pre_rotation(source, target, rotation_axis)
    identity = torch.eye(3, dtype=rotation.dtype, device=rotation.device)
    return torch.where(upright[:, None, None], rotation, identity.expand_as(rotation))


def _axis_align_poses(
    object_pose: torch.Tensor,
    grasp_pose: torch.Tensor,
    *,
    pre_grasp_distance: float,
    lift_height: float,
    internal_axis: torch.Tensor,
    target_axis: torch.Tensor,
    alignment_twist_rad: float | torch.Tensor = 0.0,
    alignment_offset_m: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mirror AxisAlign for an explicit grasp and frozen axis-compatible twist."""
    source, target, rotation_axis, angle = _axis_alignment_parameters(
        object_pose, internal_axis, target_axis
    )
    upright, pre_rotation = _upright_grasp_pre_rotation(source, target, rotation_axis)
    pre_rotated = grasp_pose.clone()
    pre_rotated[:, :3, :3] = torch.matmul(pre_rotation, grasp_pose[:, :3, :3])
    grasp = torch.where(upright[:, None, None], pre_rotated, grasp_pose)
    pre_grasp = pre_grasp_pose(grasp, pre_grasp_distance)
    lift = grasp.clone()
    lift[:, 2, 3] += lift_height
    object_to_eef = torch.bmm(pose_inv(object_pose), grasp)
    lifted_object = torch.bmm(lift, pose_inv(object_to_eef))
    aligned_object = lifted_object.clone()
    aligned_object[:, :3, :3] = torch.bmm(
        axis_angle_to_rotation_matrix(rotation_axis * angle[:, None]),
        lifted_object[:, :3, :3],
    )
    twists = torch.as_tensor(
        alignment_twist_rad, dtype=object_pose.dtype, device=object_pose.device
    ).reshape(-1)
    if (
        twists.numel() not in (1, object_pose.shape[0])
        or not torch.isfinite(twists).all()
    ):
        raise ValueError(
            "alignment_twist_rad must be scalar or match the object batch."
        )
    twist_rotation = axis_angle_to_rotation_matrix(
        target * twists.expand(object_pose.shape[0])[:, None]
    )
    aligned_object[:, :3, :3] = torch.bmm(twist_rotation, aligned_object[:, :3, :3])
    if alignment_offset_m is not None:
        offset = alignment_offset_m.to(
            device=object_pose.device, dtype=object_pose.dtype
        )
        if offset.shape == (3,):
            offset = offset.expand(object_pose.shape[0], -1)
        if (
            offset.shape != (object_pose.shape[0], 3)
            or not torch.isfinite(offset).all()
        ):
            raise ValueError("alignment_offset_m must match the object batch.")
        aligned_object[:, :3, 3] += offset
    aligned = torch.bmm(aligned_object, object_to_eef)
    return torch.stack((pre_grasp, grasp, lift, aligned), dim=1)


def _axis_align_inward_distances(
    config: Mapping[str, object],
) -> tuple[float, ...] | None:
    """Validate an explicitly configured, ordered position realisation search."""
    if "alignment_inward_candidates_m" not in config:
        return None
    if "alignment_offset_m" in config:
        raise ValueError("Choose alignment_offset_m or alignment_inward_candidates_m.")
    values = config["alignment_inward_candidates_m"]
    if (
        not isinstance(values, (list, tuple))
        or not values
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values
        )
        or values[0] != 0
        or any(right <= left for left, right in zip(values, values[1:]))
    ):
        raise ValueError(
            "alignment_inward_candidates_m must be finite, nonnegative, strictly "
            "increasing and start at zero."
        )
    return tuple(float(v) for v in values)


def _axis_align_offset_candidates(
    config: Mapping[str, object],
) -> tuple[tuple[float, float, float], ...] | None:
    """Validate ordered world-space alternatives, exclusive of other offset rules."""
    if "alignment_offset_candidates_m" not in config:
        return None
    if "alignment_offset_m" in config or "alignment_inward_candidates_m" in config:
        raise ValueError(
            "Choose alignment_offset_candidates_m, alignment_offset_m or "
            "alignment_inward_candidates_m."
        )
    values = config["alignment_offset_candidates_m"]
    if (
        not isinstance(values, (list, tuple))
        or not values
        or any(
            not isinstance(row, (list, tuple))
            or len(row) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)
            for row in values
        )
    ):
        raise ValueError(
            "alignment_offset_candidates_m must be a nonempty ordered list "
            "of finite three-dimensional world-space offsets."
        )
    return tuple(tuple(float(v) for v in row) for row in values)


def _axis_align_grasp_order(
    rotation_axis: torch.Tensor, candidates: torch.Tensor, costs: torch.Tensor
) -> torch.Tensor:
    """Keep perpendicular-first grasp ranking, with cost breaking equal scores."""
    error = torch.abs(
        torch.nn.functional.normalize(candidates[:, :3, 1], dim=1)
        @ rotation_axis.to(device=candidates.device)
    )
    by_cost = torch.argsort(costs)
    quantized = torch.round(error[by_cost] / 1.0e-6)
    return by_cost[torch.argsort(quantized, stable=True)]


def _select_axis_grasp(
    scenario: "AtomicSkillScenario",
    handle: "AtomicObjectHandle",
    object_pose: torch.Tensor,
    approach: torch.Tensor,
    start_qpos: torch.Tensor,
    start_pose: torch.Tensor,
    rotation_axis: torch.Tensor,
    distances: tuple[float, ...] | None,
    *,
    offset_candidates: tuple[tuple[float, float, float], ...] | None = None,
    reference_protocol: ProtocolCfg | None = None,
    grasp_parameters: Mapping[str, object],
    build_poses: Callable[..., torch.Tensor],
    seed: int,
    closure_tcp_rotation: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Freeze the first independently reachable position/grasp for every row.

    Offset order has priority over the existing grasp ranking. Each bounded
    search reuses the same declared geometry pool and original environment;
    only ordinary exhausted-pool results allow the next offset. No evaluated
    planner or physical policy outcome participates in this preparation rule.
    ``closure_tcp_rotation`` ``(B, 3, 3)`` is the world TCP rotation each row
    closes with; the pool's closure support check evaluates candidates there.
    """
    if distances is not None:
        base = scenario.robot.get_control_part_base_pose(
            name=scenario.control_part, to_matrix=True
        ).to(object_pose)
        inward = torch.zeros_like(object_pose[:, :3, 3])
        inward[:, :2] = base[:, :2, 3] - object_pose[:, :2, 3]
        inward = torch.nn.functional.normalize(inward, dim=-1)
        candidates = [inward * distance for distance in distances]
        values = list(distances)
        value_key = "inward_distance_m"
        kind = "ordered_inward_offsets_then_grasp"
        candidates_key = "inward_candidates_m"
    else:
        if offset_candidates is None:
            raise ValueError("AxisAlign position search requires declared offsets.")
        candidates = [
            object_pose.new_tensor(offset).expand(len(object_pose), -1)
            for offset in offset_candidates
        ]
        values = [list(offset) for offset in offset_candidates]
        value_key = "offset_m"
        kind = "ordered_offsets_then_grasp"
        candidates_key = "offset_candidates_m"
    pools = scenario._ranked_antipodal_grasp_pools(
        handle,
        object_pose,
        approach,
        seed=seed,
        n_sample=int(grasp_parameters["grasp_sample_count"]),
        max_candidates=int(grasp_parameters["grasp_max_candidates"]),
        alignment_max_angle_deg=float(
            grasp_parameters["grasp_alignment_max_angle_deg"]
        ),
        filter_alignment_before_ranking=grasp_parameters.get(
            "grasp_filter_before_ranking", False
        ),
        row_rank=lambda row, candidates, costs: _axis_align_grasp_order(
            rotation_axis[row], candidates, costs
        ),
        closure_tcp_rotation=closure_tcp_rotation,
    )
    selected = torch.stack([pool[0] for pool in pools])
    found = torch.zeros(len(object_pose), device=object_pose.device, dtype=torch.bool)
    selected_offsets = torch.zeros_like(object_pose[:, :3, 3])
    rows: list[dict[str, object]] = [
        {"env_index": row, f"selected_{value_key}": None, "rejected": []}
        for row in range(len(object_pose))
    ]
    for value, candidate in zip(values, candidates, strict=True):
        offsets = torch.where(found[:, None], selected_offsets, candidate)

        def waypoint_poses(grasp: torch.Tensor) -> Sequence[torch.Tensor]:
            return build_poses(
                object_pose,
                nearest_half_turn_pose(grasp, start_pose),
                alignment_offset_m=offsets,
            ).unbind(dim=1)

        previous_found = found
        selected, found = scenario._screen_antipodal_grasp_rows(
            pools,
            approach,
            start_qpos,
            alignment_max_angle_deg=float(
                grasp_parameters["grasp_alignment_max_angle_deg"]
            ),
            waypoint_poses=waypoint_poses,
            initial_selection=selected,
            initial_found=found,
            reference_protocol=reference_protocol,
        )
        accepted = found & ~previous_found
        selected_offsets = torch.where(accepted[:, None], offsets, selected_offsets)
        for row, (already, solved) in enumerate(
            zip(previous_found.tolist(), found.tolist())
        ):
            if already:
                continue
            if solved:
                rows[row][f"selected_{value_key}"] = value
            else:
                rows[row]["rejected"].append(
                    {
                        value_key: value,
                        "result": "unresolved_search",
                        "reason": "Declared grasp pool has no independently solved complete pose chain.",
                    }
                )
        if bool(found.all().item()):
            break
    if not bool(found.all().item()):
        failed = torch.nonzero(~found, as_tuple=False).flatten().cpu().tolist()
        raise _AntipodalGraspSearchError(
            f"AxisAlign environment rows {failed} have no independently reachable "
            f"realisation at declared {candidates_key} {values}: "
            f"{[rows[row] for row in failed]}"
        )
    return (
        nearest_half_turn_pose(selected, start_pose),
        selected_offsets,
        {
            "kind": kind,
            candidates_key: values,
            "rows": rows,
        },
    )


class _AxisAlignCases(AtomicSkillCaseProvider):
    """Grasp an object, lift it, and align one of its axes to a world axis."""

    skill_id = "axis_align"
    requires_gripper = True

    def generate_case(
        self,
        scenario: "AtomicSkillScenario",
        suite: SuiteCfg,
        track: TrackCfg,
        config: Mapping[str, object],
        *,
        seed: int,
        batch_size: int,
    ) -> BenchmarkCase:
        start_pose_mode = config.get("start_pose_mode", "pre_pick")
        if start_pose_mode not in {"pre_pick", "pre_grasp"}:
            raise ValueError("AxisAlign start_pose_mode must be pre_pick or pre_grasp.")
        object_id = config.get("object")
        if not isinstance(object_id, str) or not object_id:
            raise ValueError("AxisAlign cases must reference a non-empty object id.")
        offset_candidates = _axis_align_offset_candidates(config)
        inward_distances = _axis_align_inward_distances(config)
        handle = scenario.activate_object(object_id)
        scenario.restore_base_robot()
        object_pose, settle_steps = _settle_object_pose(
            scenario, handle, config, seed=seed, stream=501
        )
        device = object_pose.device
        approach = torch.tensor(
            _unit_vector(
                config.get("approach_direction"),
                name="approach_direction",
                default=(0.0, 0.0, -1.0),
            ),
            dtype=torch.float32,
            device=device,
        )
        internal_axis = torch.tensor(
            _unit_vector(
                config.get("internal_axis"),
                name="internal_axis",
                default=(1.0, 0.0, 0.0),
            ),
            dtype=torch.float32,
            device=device,
        )
        target_axis = torch.tensor(
            _unit_vector(
                config.get("target_axis"), name="target_axis", default=(0.0, 0.0, 1.0)
            ),
            dtype=torch.float32,
            device=device,
        )
        pre_grasp_distance = float(config.get("pre_grasp_distance_m", 0.15))
        lift_height = float(config.get("lift_height_m", 0.16))
        if start_pose_mode == "pre_pick":
            _set_pre_pick_start(scenario, object_pose, config, skill="AxisAlign")
        start_qpos, full_start_qpos = snapshot_case_qpos(
            scenario.robot, scenario.control_part
        )
        start_pose = scenario.robot.compute_fk(
            start_qpos, name=scenario.control_part, to_matrix=True
        )

        def poses(
            pose_object: torch.Tensor,
            grasp: torch.Tensor,
            *,
            alignment_offset_m: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return _axis_align_poses(
                pose_object,
                grasp,
                pre_grasp_distance=pre_grasp_distance,
                lift_height=lift_height,
                internal_axis=internal_axis,
                target_axis=target_axis,
                alignment_twist_rad=torch.as_tensor(
                    config.get("alignment_twist_rad", 0.0),
                    dtype=object_pose.dtype,
                    device=device,
                ),
                alignment_offset_m=(
                    torch.as_tensor(
                        config["alignment_offset_m"],
                        dtype=object_pose.dtype,
                        device=device,
                    )
                    if alignment_offset_m is None and "alignment_offset_m" in config
                    else alignment_offset_m
                ),
            )

        source_axis, world_target_axis, rotation_axis, _ = _axis_alignment_parameters(
            object_pose, internal_axis, target_axis
        )

        def perpendicular_first(
            row: int, candidates: torch.Tensor, costs: torch.Tensor
        ) -> torch.Tensor:
            return _axis_align_grasp_order(rotation_axis[row], candidates, costs)

        grasp = _grasp_parameters(config)
        selected_offsets = None
        realisation = None
        if inward_distances is not None or offset_candidates is not None:
            if grasp["grasp_source"] != "antipodal":
                raise ValueError("AxisAlign position search requires antipodal grasps.")
            sampled, selected_offsets, realisation = _select_axis_grasp(
                scenario,
                handle,
                object_pose,
                approach,
                start_qpos,
                start_pose,
                rotation_axis,
                inward_distances,
                offset_candidates=offset_candidates,
                reference_protocol=(
                    suite.protocol if offset_candidates is not None else None
                ),
                grasp_parameters=grasp,
                build_poses=poses,
                seed=seed,
                # Upright rows close at the pre-rotated grasp, not the sample.
                closure_tcp_rotation=_upright_grasp_closure_rotation(
                    source_axis, world_target_axis, rotation_axis
                ),
            )
        elif grasp["grasp_source"] == "antipodal":
            sampled = scenario.screen_antipodal_grasp(
                handle,
                object_pose,
                approach,
                seed=seed,
                start_qpos=start_qpos,
                n_sample=int(grasp["grasp_sample_count"]),
                max_candidates=int(grasp["grasp_max_candidates"]),
                alignment_max_angle_deg=float(grasp["grasp_alignment_max_angle_deg"]),
                **(
                    {"filter_alignment_before_ranking": True}
                    if grasp.get("grasp_filter_before_ranking", False)
                    else {}
                ),
                waypoint_poses=lambda pose: poses(
                    object_pose, nearest_half_turn_pose(pose, start_pose)
                ).unbind(dim=1),
                row_rank=perpendicular_first,
                closure_tcp_rotation=_upright_grasp_closure_rotation(
                    source_axis, world_target_axis, rotation_axis
                ),
            )
        else:
            sampled = _fixed_grasp(object_pose, config, seed=seed, stream=502)
            object_to_eef = torch.bmm(pose_inv(object_pose[:1]), sampled)
            sampled = torch.bmm(object_pose, object_to_eef.expand(batch_size, -1, -1))
        grasp_pose = nearest_half_turn_pose(sampled, start_pose)
        targets = poses(object_pose, grasp_pose, alignment_offset_m=selected_offsets)
        if start_pose_mode == "pre_grasp":
            # Use the already screened approach pose as the declared start,
            # without imposing another tool tilt at a fixed world height.
            # The complete approach/grasp/lift/alignment chain remains required.
            pre_grasp_qpos = scenario.solve_reference_qpos(start_qpos, targets[:, :1])[
                :, 0
            ]
            scenario.set_robot_start(pre_grasp_qpos, open_gripper=True)
            start_qpos, full_start_qpos = snapshot_case_qpos(
                scenario.robot, scenario.control_part
            )
        references = scenario.solve_reference_qpos(start_qpos, targets)
        return BenchmarkCase(
            suite_version=suite.suite_version,
            track=track.id,
            scenario_id=self.skill_id,
            case_id=_case_identity(
                track, self.skill_id, config, seed=seed, batch_size=batch_size
            ),
            seed=seed,
            batch_size=batch_size,
            num_waypoints=targets.shape[1],
            path_shape="approach_grasp_lift_align",
            start_state_bin=start_pose_mode,
            start_qpos=start_qpos,
            target_waypoints=targets,
            reference_qpos=references,
            robot_id=suite.robot.id,
            skill_id=self.skill_id,
            object_id=handle.object_id,
            task_difficulty=difficulty(config),
            primary_success="physical_skill_success",
            full_start_qpos=full_start_qpos,
            case_parameters={
                **(
                    {"start_pose_mode": start_pose_mode}
                    if "start_pose_mode" in config
                    else {}
                ),
                "sample_count": int(config.get("sample_count", 180)),
                **grasp,
                "hand_interp_steps": int(config.get("hand_interp_steps", 12)),
                "approach_direction": approach.detach().cpu().tolist(),
                "pre_grasp_distance_m": pre_grasp_distance,
                "lift_height_m": lift_height,
                "pre_action_settle_steps": settle_steps,
                "object_initial_pose": object_pose.detach().cpu().tolist(),
                "grasp_pose": grasp_pose.detach().cpu().tolist(),
                "object_config": dict(handle.config),
                "internal_axis": internal_axis.detach().cpu().tolist(),
                "target_axis": target_axis.detach().cpu().tolist(),
                **(
                    {"alignment_twist_rad": config["alignment_twist_rad"]}
                    if "alignment_twist_rad" in config
                    else {}
                ),
                **(
                    {
                        "alignment_offset_m": selected_offsets.detach().cpu().tolist(),
                        "alignment_realisation": realisation,
                    }
                    if selected_offsets is not None
                    else (
                        {"alignment_offset_m": config["alignment_offset_m"]}
                        if "alignment_offset_m" in config
                        else {}
                    )
                ),
                "randomization": randomization_parameters(config, seed=seed),
                "difficulty_factors": dict(config.get("difficulty_factors", {})),
            },
        )

    def build_invocation(
        self,
        scenario: "AtomicSkillScenario",
        case: BenchmarkCase,
        adapter: "PlannerAdapter",
    ) -> SkillInvocation:
        del adapter
        device = scenario.robot.device
        parameters = case.case_parameters
        handle = scenario.object_handle(case.object_id)
        semantics = _object_semantics(
            handle,
            AxisAlignAffordance(
                internal_axis=torch.tensor(
                    parameters["internal_axis"], dtype=torch.float32, device=device
                )
            ),
        )
        return scenario.require_engine().make_invocation(
            self.skill_id,
            AxisAlignGoal(
                semantics,
                grasp_xpos=case_pose(case, "grasp_pose", device=device),
            ),
            control_parts=_primary_control_parts(scenario, "AxisAlign"),
            motion_policy=MotionPolicy(
                strategy="motion_gen",
                sample_count=int(parameters["sample_count"]),
            ),
            skill_options=AxisAlignOptions(
                alignment_twist_rad=torch.as_tensor(
                    parameters.get("alignment_twist_rad", 0.0),
                    dtype=torch.float32,
                    device=device,
                ),
                alignment_offset_m=torch.as_tensor(
                    parameters.get("alignment_offset_m", [0.0, 0.0, 0.0]),
                    dtype=torch.float32,
                    device=device,
                ),
                target_axis=torch.tensor(
                    parameters["target_axis"], dtype=torch.float32, device=device
                ),
                approach_direction=torch.tensor(
                    parameters["approach_direction"], dtype=torch.float32, device=device
                ),
                pre_grasp_distance=float(parameters["pre_grasp_distance_m"]),
                lift_height=float(parameters["lift_height_m"]),
                hand_interp_steps=int(parameters["hand_interp_steps"]),
            ),
        )

    def lift_segment_start(self, compiled: CompiledTrajectory) -> int | None:
        """Return the start of the held-object manipulation segment."""
        return compiled.segment(0, "manipulate").start

    def replay_observation_windows(
        self, compiled: CompiledTrajectory, case: BenchmarkCase
    ) -> tuple[ReplayObservationWindow, ...]:
        """Collect grasp state, alignment motion and terminal retention."""
        del case
        close = compiled.segment(0, "close")
        segment = compiled.segment(0, "manipulate")
        waypoint_count = compiled.trajectory.waypoint_count
        return (
            ReplayObservationWindow(
                "axis_align_grasp",
                close.start,
                close.stop,
                frozenset({"gripper_contact", "gripper_qpos"}),
            ),
            ReplayObservationWindow(
                "axis_align_actuation",
                segment.start,
                segment.stop,
                frozenset({"object_pose"}),
            ),
            ReplayObservationWindow(
                "axis_align_settle",
                waypoint_count,
                waypoint_count,
                frozenset({"gripper_contact", "object_pose", "gripper_qpos"}),
                include_settle=True,
            ),
        )

    def physical_evaluator(self) -> _AxisAlignEvaluator:
        """Return the v1 AxisAlign evaluator."""
        return _AxisAlignEvaluator()


# ---------------------------------------------------------------------------
# PushObject
# ---------------------------------------------------------------------------


class _PushObjectEvaluator:
    """Evaluate contact proxy, planar displacement, and settled support pose."""

    def evaluate(
        self,
        case: BenchmarkCase,
        observation: ExecutionObservation,
        motion_outcomes: tuple[CaseOutcome, ...],
    ) -> tuple[PhysicalEvaluation, ...]:
        del motion_outcomes
        contact = replay_trace(observation, "push_contact")
        actuation = replay_trace(observation, "push_actuation")
        settle = replay_trace(observation, "push_settle")
        batches: list[Sequence[Mapping[str, StageEvidence]]] = []
        if contact is not None and contact.object_pose is not None:
            contact_motion = torch.linalg.vector_norm(
                contact.object_pose[-1, :, :3, 3] - contact.object_pose[0, :, :3, 3],
                dim=-1,
            )
            batches.append(
                stage_evidence_batch(
                    valid_mask=trace_validity(contact, observation=observation),
                    stage_id="contacted",
                    window="contact_end",
                    measurements={
                        "contact_established": contact_motion
                        > float(
                            case.case_parameters.get(
                                "contact_motion_threshold_m", 1.0e-5
                            )
                        )
                    },
                    method="object_motion_during_contact",
                    source="measured_proxy",
                )
            )
        if actuation is not None and actuation.object_pose is not None:
            poses = actuation.object_pose
            initial = torch.as_tensor(
                case.case_parameters["object_initial_pose"],
                dtype=poses.dtype,
                device=poses.device,
            )
            target = case_pose(case, "target_object_pose", device=poses.device).to(
                dtype=poses.dtype
            )
            normal = torch.nn.functional.normalize(target[:, :3, 2], dim=-1)
            desired = target[:, :3, 3] - initial[:, :3, 3]
            desired -= (desired * normal).sum(dim=-1, keepdim=True) * normal
            direction = torch.nn.functional.normalize(desired, dim=-1)
            actual = poses[-1, :, :3, 3] - initial[:, :3, 3]
            residual = target[:, :3, 3] - poses[-1, :, :3, 3]
            residual -= (residual * normal).sum(dim=-1, keepdim=True) * normal
            batches.append(
                stage_evidence_batch(
                    valid_mask=trace_validity(actuation, observation=observation),
                    stage_id="pushed",
                    window="actuation_end",
                    measurements={
                        "signed_displacement_m": (actual * direction).sum(dim=-1),
                        "in_plane_error_m": torch.linalg.vector_norm(residual, dim=-1),
                    },
                    method="object_push_segment_end",
                )
            )
        if settle is not None and settle.object_pose is not None:
            final = settle.object_pose[-1]
            target = case_pose(case, "target_object_pose", device=final.device).to(
                dtype=final.dtype
            )
            normal = torch.nn.functional.normalize(target[:, :3, 2], dim=-1)
            final_normal = torch.nn.functional.normalize(final[:, :3, 2], dim=-1)
            support_error = (
                ((final[:, :3, 3] - target[:, :3, 3]) * normal).sum(dim=-1).abs()
            )
            residual = target[:, :3, 3] - final[:, :3, 3]
            residual -= (residual * normal).sum(dim=-1, keepdim=True) * normal
            batches.append(
                stage_evidence_batch(
                    valid_mask=trace_validity(settle, observation=observation),
                    stage_id="on_support_plane",
                    window="terminal_settle",
                    measurements={
                        "on_support_plane": support_error
                        <= float(
                            case.case_parameters.get(
                                "support_plane_tolerance_m",
                                _TASK_POSITION_TOLERANCE_M,
                            )
                        ),
                        "in_plane_error_m": torch.linalg.vector_norm(residual, dim=-1),
                        "tilt_error_rad": torch.arccos(
                            torch.clamp((final_normal * normal).sum(dim=-1), -1.0, 1.0)
                        ),
                    },
                    method="terminal_object_support_pose",
                )
            )
        evidence = (
            merge_stage_evidence_batches(*batches)
            if batches
            else tuple({} for _ in range(case.batch_size))
        )
        return evaluate_skill_stage_batch("push_object", evidence)


def _push_contact_frame(
    object_pose: torch.Tensor,
    target_pose: torch.Tensor,
    *,
    contact_along_target_face: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return support normal, push direction and distance, frame, and contact axis."""
    normal = torch.nn.functional.normalize(target_pose[:, :3, 2], dim=1)
    displacement = target_pose[:, :3, 3] - object_pose[:, :3, 3]
    planar = displacement - (displacement * normal).sum(dim=1, keepdim=True) * normal
    distance = torch.linalg.vector_norm(planar, dim=1, keepdim=True)
    if bool((distance <= 1.0e-6).any().item()):
        raise ValueError("PushObject cases need a non-zero in-plane displacement.")
    direction = planar / distance
    frame = torch.eye(4, dtype=torch.float32, device=object_pose.device).repeat(
        object_pose.shape[0], 1, 1
    )
    frame[:, :3, 2] = -normal
    x_axis = target_pose[:, :3, 0]
    x_axis = x_axis - (x_axis * normal).sum(dim=1, keepdim=True) * normal
    frame[:, :3, 0] = torch.nn.functional.normalize(x_axis, dim=1)
    frame[:, :3, 1] = torch.linalg.cross(frame[:, :3, 2], frame[:, :3, 0], dim=1)
    contact_axis = direction
    if contact_along_target_face:
        axes = torch.stack(
            (frame[:, :3, 0], -frame[:, :3, 0], frame[:, :3, 1], -frame[:, :3, 1]),
            dim=1,
        )
        nearest = (axes * direction[:, None]).sum(dim=-1).argmax(dim=1)
        contact_axis = axes[torch.arange(axes.shape[0], device=axes.device), nearest]
    return normal, direction, distance, frame, contact_axis


def _push_contact_distance_from_face(
    vertices: torch.Tensor,
    object_pose: torch.Tensor,
    target_pose: torch.Tensor,
    *,
    face_distance: float,
    object_contact_offset: torch.Tensor,
    contact_along_target_face: bool,
) -> float:
    """Return the centre contact distance that keeps ``face_distance`` behind the face.

    Args:
        vertices: Object-local vertices, shape ``(B, V, 3)`` or ``(V, 3)``.
        object_pose: Settled object poses, shape ``(B, 4, 4)``.
        target_pose: Target object poses, shape ``(B, 4, 4)``.
        face_distance: TCP distance behind the object's rear face along the
            contact axis, in metres.
        object_contact_offset: Object-local contact-centre offset.
        contact_along_target_face: Whether the contact axis follows the
            nearest target face, as in :func:`_push_poses`.

    Returns:
        The distance from the contact centre shared by every environment.
    """
    *_, contact_axis = _push_contact_frame(
        object_pose, target_pose, contact_along_target_face=contact_along_target_face
    )
    if vertices.dim() == 2:
        vertices = vertices.expand(object_pose.shape[0], -1, -1)
    rotation = object_pose[:, :3, :3].to(dtype=torch.float32)
    local_back = torch.matmul(rotation.transpose(1, 2), -contact_axis[:, :, None])
    offset = object_contact_offset.to(device=vertices.device, dtype=torch.float32)
    extent = torch.matmul(vertices.to(torch.float32) - offset, local_back).amax(
        dim=(1, 2)
    )
    if float(extent.max() - extent.min()) > 1.0e-4:
        raise ValueError(
            "contact_distance_from_face_m needs the same rear-face extent in every "
            f"environment; got {extent.detach().cpu().tolist()}."
        )
    return float(extent.mean()) + face_distance


def _push_poses(
    object_pose: torch.Tensor,
    target_pose: torch.Tensor,
    *,
    contact_distance: float,
    approach_height: float,
    retract_height: float,
    push_overshoot: float,
    contact_frame_to_eef: torch.Tensor,
    object_contact_offset: torch.Tensor,
    contact_along_target_face: bool = False,
) -> torch.Tensor:
    """Mirror PushObject: approach, contact, pushed and retract TCP poses."""
    normal, direction, distance, frame, contact_axis = _push_contact_frame(
        object_pose, target_pose, contact_along_target_face=contact_along_target_face
    )
    contact_center = object_pose[:, :3, 3] + torch.matmul(
        object_pose[:, :3, :3],
        object_contact_offset.to(device=object_pose.device, dtype=torch.float32),
    )
    frame[:, :3, 3] = contact_center - contact_axis * contact_distance
    contact = torch.matmul(frame, contact_frame_to_eef.to(device=frame.device))
    approach = _translate(contact, normal * approach_height)
    pushed = _translate(contact, direction * (distance + push_overshoot))
    retract = _translate(pushed, normal * retract_height)
    return torch.stack((approach, contact, pushed, retract), dim=1)


class _PushObjectCases(AtomicSkillCaseProvider):
    """Close the gripper and push a rigid object to a target on its support."""

    skill_id = "push_object"
    requires_gripper = True

    def generate_case(
        self,
        scenario: "AtomicSkillScenario",
        suite: SuiteCfg,
        track: TrackCfg,
        config: Mapping[str, object],
        *,
        seed: int,
        batch_size: int,
    ) -> BenchmarkCase:
        object_id = config.get("object")
        if not isinstance(object_id, str) or not object_id:
            raise ValueError("PushObject cases must reference a non-empty object id.")
        handle = scenario.activate_object(object_id)
        scenario.restore_base_robot()
        object_pose, settle_steps = _settle_object_pose(
            scenario, handle, config, seed=seed, stream=601
        )
        scenario.randomize_robot_start(config, seed=seed, stream=602)
        start_qpos, full_start_qpos = snapshot_case_qpos(
            scenario.robot, scenario.control_part
        )
        target_pose = object_pose.clone()
        target_pose[:, :3, 3] += randomized_vector_batch(
            float_vector(
                config.get("target_object_offset_m"),
                name="target_object_offset_m",
                length=3,
                default=(0.0, 0.10, 0.0),
            ),
            config,
            jitter_name="target_object_offset_jitter_m",
            seed=seed,
            stream=603,
            batch_size=object_pose.shape[0],
            dtype=object_pose.dtype,
            device=object_pose.device,
        )
        calibration = torch.tensor(
            config.get("contact_frame_to_eef", torch.eye(4).tolist()),
            dtype=torch.float32,
            device=object_pose.device,
        )
        if calibration.shape != (4, 4):
            raise ValueError("contact_frame_to_eef must be a 4x4 matrix.")
        contact_offset = torch.tensor(
            float_vector(
                config.get("object_contact_offset_m"),
                name="object_contact_offset_m",
                length=3,
                default=(0.0, 0.0, 0.0),
            ),
            dtype=torch.float32,
            device=object_pose.device,
        )
        contact_along_target_face = bool(config.get("contact_along_target_face", False))
        face_distance = config.get("contact_distance_from_face_m")
        if face_distance is None:
            contact_distance = float(config.get("contact_distance_m", 0.03))
        elif "contact_distance_m" in config:
            raise ValueError(
                "PushObject cases set contact_distance_m or "
                "contact_distance_from_face_m, not both."
            )
        else:
            # Sized variants keep the clearance behind the face actually pushed.
            contact_distance = _push_contact_distance_from_face(
                handle.entity.get_vertices(scale=True),
                object_pose,
                target_pose,
                face_distance=float(face_distance),
                object_contact_offset=contact_offset,
                contact_along_target_face=contact_along_target_face,
            )
        options = PushObjectOptions(
            hand_interp_steps=int(config.get("hand_interp_steps", 12)),
            approach_height=float(config.get("approach_height_m", 0.1)),
            retract_height=float(config.get("retract_height_m", 0.1)),
            contact_distance=contact_distance,
            push_overshoot=float(config.get("push_overshoot_m", 0.0)),
            object_contact_offset=contact_offset,
            contact_frame_to_eef=calibration,
            contact_along_target_face=contact_along_target_face,
        )
        targets = _push_poses(
            object_pose,
            target_pose,
            contact_distance=options.contact_distance,
            approach_height=options.approach_height,
            retract_height=options.retract_height,
            push_overshoot=options.push_overshoot,
            contact_frame_to_eef=calibration,
            object_contact_offset=contact_offset,
            contact_along_target_face=options.contact_along_target_face,
        )
        references = scenario.solve_reference_qpos(start_qpos, targets)
        return BenchmarkCase(
            suite_version=suite.suite_version,
            track=track.id,
            scenario_id=self.skill_id,
            case_id=_case_identity(
                track, self.skill_id, config, seed=seed, batch_size=batch_size
            ),
            seed=seed,
            batch_size=batch_size,
            num_waypoints=targets.shape[1],
            path_shape="approach_contact_push_retract",
            start_state_bin="pre_action",
            start_qpos=start_qpos,
            target_waypoints=targets,
            reference_qpos=references,
            robot_id=suite.robot.id,
            skill_id=self.skill_id,
            object_id=handle.object_id,
            task_difficulty=difficulty(config),
            primary_success="physical_skill_success",
            full_start_qpos=full_start_qpos,
            case_parameters={
                "sample_count": int(config.get("sample_count", 160)),
                "hand_interp_steps": options.hand_interp_steps,
                "approach_height_m": options.approach_height,
                "retract_height_m": options.retract_height,
                "contact_distance_m": options.contact_distance,
                "contact_distance_from_face_m": (
                    None if face_distance is None else float(face_distance)
                ),
                "push_overshoot_m": options.push_overshoot,
                "contact_frame_to_eef": calibration.detach().cpu().tolist(),
                "object_contact_offset_m": contact_offset.detach().cpu().tolist(),
                "contact_along_target_face": options.contact_along_target_face,
                "hand_grasp_qpos": case_hand_qpos(config, "hand_grasp_qpos"),
                "pre_action_settle_steps": settle_steps,
                "object_initial_pose": object_pose.detach().cpu().tolist(),
                "target_object_pose": target_pose.detach().cpu().tolist(),
                "object_config": dict(handle.config),
                "contact_motion_threshold_m": float(
                    config.get("contact_motion_threshold_m", 1.0e-5)
                ),
                "support_plane_tolerance_m": float(
                    config.get("support_plane_tolerance_m", _TASK_POSITION_TOLERANCE_M)
                ),
                "randomization": randomization_parameters(config, seed=seed),
                "difficulty_factors": dict(config.get("difficulty_factors", {})),
            },
        )

    def build_invocation(
        self,
        scenario: "AtomicSkillScenario",
        case: BenchmarkCase,
        adapter: "PlannerAdapter",
    ) -> SkillInvocation:
        del adapter
        device = scenario.robot.device
        parameters = case.case_parameters
        handle = scenario.object_handle(case.object_id)
        return scenario.require_engine().make_invocation(
            self.skill_id,
            PushObjectGoal(
                _object_semantics(handle, Affordance()),
                target_pose=case_pose(case, "target_object_pose", device=device),
            ),
            control_parts=_primary_control_parts(scenario, "PushObject"),
            motion_policy=benchmark_motion_policy(
                self.skill_id, int(parameters["sample_count"])
            ),
            skill_options=PushObjectOptions(
                hand_interp_steps=int(parameters["hand_interp_steps"]),
                approach_height=float(parameters["approach_height_m"]),
                retract_height=float(parameters["retract_height_m"]),
                contact_distance=float(parameters["contact_distance_m"]),
                push_overshoot=float(parameters["push_overshoot_m"]),
                object_contact_offset=torch.tensor(
                    parameters["object_contact_offset_m"],
                    dtype=torch.float32,
                    device=device,
                ),
                contact_frame_to_eef=torch.tensor(
                    parameters["contact_frame_to_eef"],
                    dtype=torch.float32,
                    device=device,
                ),
                contact_along_target_face=bool(
                    parameters.get("contact_along_target_face", False)
                ),
            ),
            control_overrides=hand_command_override(
                GRASP_COMMAND,
                parameters.get("hand_grasp_qpos"),
                device=device,
            ),
        )

    def replay_observation_windows(
        self, compiled: CompiledTrajectory, case: BenchmarkCase
    ) -> tuple[ReplayObservationWindow, ...]:
        """Collect contact, push, and terminal support-plane evidence."""
        del case
        contact = compiled.segment(0, "contact")
        push = compiled.segment(0, "push")
        waypoint_count = compiled.trajectory.waypoint_count
        return (
            ReplayObservationWindow(
                "push_contact",
                contact.start,
                push.stop,
                frozenset({"object_pose"}),
            ),
            ReplayObservationWindow(
                "push_actuation",
                push.start,
                push.stop,
                frozenset({"object_pose"}),
            ),
            ReplayObservationWindow(
                "push_settle",
                waypoint_count,
                waypoint_count,
                frozenset({"object_pose"}),
                include_settle=True,
            ),
        )

    def physical_evaluator(self) -> _PushObjectEvaluator:
        """Return the v1 PushObject evaluator."""
        return _PushObjectEvaluator()


register_atomic_skill_provider("open_door", _OpenDoorCases)
register_atomic_skill_provider("pour", _PourCases)
register_atomic_skill_provider("axis_align", _AxisAlignCases)
register_atomic_skill_provider("push_object", _PushObjectCases)
