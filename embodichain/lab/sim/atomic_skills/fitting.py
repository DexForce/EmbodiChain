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

"""Identify explicit motion goals and reconstruct them through native skills."""

from __future__ import annotations

from dataclasses import asdict, replace
import time
from typing import Any, TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from embodichain.compute.trajectory.phase_alignment import align_joint_phase
from embodichain.compute.trajectory.splicing import (
    _connect_joint_segment,
    _replacement_diagnostics,
    joint_path_diagnostics,
    splice_joint_segment,
)
from embodichain.data_pipeline.skill_fitting import JointRecording
from embodichain.utils import configclass
from .control import OPEN_COMMAND, GRASP_COMMAND
from .policies import MotionPolicy, RecoveryPolicy
from .primitives import (
    GraspGoal,
    PickUpMotionGoal,
    PickUpOptions,
    SlideMotionGoal,
    SlideOptions,
    TwistMotionGoal,
    TwistOptions,
    HandOverMotionGoal,
    HandOverOptions,
)
from .state import RobotObservation

if TYPE_CHECKING:
    from .engine import AtomicSkillEngine

__all__ = ["SkillFitCfg", "fit_skill_segment"]


@configclass
class SkillFitCfg:
    """Finite fitting budgets and acceptance tolerances in physical units."""

    control_dt: float = 0.01
    blend_samples: int = 12
    max_samples: int = 20_000
    max_candidates: int = 3
    max_seconds: float = 120.0
    max_joint_rmse: float = 0.15
    max_tcp_rmse_m: float = 0.015
    max_rotation_rmse_rad: float = 0.08
    max_contact_error_m: float = 0.005
    max_contact_rotation_rad: float = 0.03
    min_twist_angle_rad: float = 0.05
    grasp_sample_count: int = 4000
    grasp_max_candidates: int = 64
    grasp_rotation_weight_m: float = 0.05
    grasp_approach_deviation_rad: float = np.pi / 3
    grasp_filter_ground_collision: bool = False
    max_grasp_distance_m: float = 0.2
    grasp_contact_inset_m: float = 0.004

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            if key == "grasp_filter_ground_collision":
                if type(value) is not bool:
                    raise ValueError("grasp_filter_ground_collision must be a boolean.")
                continue
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"SkillFitCfg.{key} must be finite and positive.")
        for key in (
            "blend_samples",
            "max_samples",
            "max_candidates",
            "grasp_sample_count",
            "grasp_max_candidates",
        ):
            if type(getattr(self, key)) is not int:
                raise ValueError(f"{key} must be an integer.")
        if (
            self.max_candidates > 9
            or self.max_samples > 200_000
            or self.blend_samples < 4
            or self.grasp_sample_count > 100_000
            or self.grasp_max_candidates > 256
        ):
            raise ValueError("Fitting budgets are outside supported bounds.")
        if self.grasp_approach_deviation_rad > np.pi / 2:
            raise ValueError("grasp_approach_deviation_rad must not exceed pi/2.")


def _transitions(
    q: np.ndarray, opened: np.ndarray, closed: np.ndarray
) -> tuple[list, list]:
    delta = closed - opened
    progress = ((q - opened) @ delta) / (delta @ delta)
    changes = np.diff(progress)
    result = []
    for sign in (1, -1):
        ids = np.flatnonzero(sign * changes > max(1e-5, np.ptp(progress) * 1e-3)) + 1
        groups = np.split(ids, np.flatnonzero(np.diff(ids) > 2) + 1) if len(ids) else []
        # A meaningful open/close event covers at least 10% of the profile travel.
        result.append(
            [
                (int(g[0] - 1), int(g[-1] + 1))
                for g in groups
                if len(g) and abs(progress[g[-1]] - progress[g[0] - 1]) >= 0.1
            ]
        )
    return result[0], result[1]


def _rot_error(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(
        left[..., :3, :3] @ right[..., :3, :3].swapaxes(-1, -2)
    ).magnitude()


def _approach(
    poses: np.ndarray, close_start: int, *, relaxed: bool = False
) -> tuple[np.ndarray, float, int]:
    grasp = poses[close_start]
    if relaxed:
        # Real approach motion may rotate and contain measurement noise. Estimate
        # its final direction over a finite window, rather than demanding that
        # multiple observed rotations coincide to 3e-5 radians.
        if close_start < 6:
            raise ValueError("Select an approach before the closing event.")
        index = max(1, close_start // 2)
        offset = grasp[:3, 3] - np.median(
            poses[max(0, index - 2) : index + 3, :3, 3], axis=0
        )
        distance = float(np.linalg.norm(offset))
        if distance < 1e-4:
            raise ValueError("Approach displacement is not observable.")
        direction = offset / distance
        # A curved reach is not its final contact approach. Prefer the robust
        # calibrated TCP +Z near closure when it agrees with the observed
        # displacement within 45 degrees; retain displacement for other TCP
        # conventions or a genuinely side-on reach.
        axis = np.median(
            poses[max(0, close_start - 4) : close_start + 1, :3, 2], axis=0
        )
        axis /= np.linalg.norm(axis)
        if np.dot(axis, direction) >= np.sqrt(0.5):
            direction = axis
            distance = float(np.dot(offset, direction))
        return direction, distance, index
    candidates = np.flatnonzero(_rot_error(poses[:close_start], grasp) < 0.00003)
    if len(candidates) < 2:
        raise ValueError("No stable TCP orientation before grasp; provide phase hints.")
    # The farthest point after attaining the grasp orientation is the pre-grasp.
    offsets = grasp[:3, 3] - poses[candidates, :3, 3]
    norms = np.linalg.norm(offsets, axis=1)
    index = int(candidates[np.flatnonzero(norms >= np.max(norms) - 1e-8)[-1]])
    distance = float(np.max(norms))
    if distance < 1e-4:
        raise ValueError("Approach displacement is not observable.")
    return (grasp[:3, 3] - poses[index, :3, 3]) / distance, distance, index


def _twist_line(
    poses: np.ndarray, minimum_angle: float
) -> tuple[np.ndarray, np.ndarray, float, float]:
    rotation = Rotation.from_matrix(poses[:, :3, :3] @ poses[0, :3, :3].T)
    vectors = rotation.as_rotvec()
    _, singular, vt = np.linalg.svd(vectors, full_matrices=False)
    axis = vt[0]
    angles = np.unwrap(vectors @ axis)
    angle = float(angles[-1])
    if abs(angle) < minimum_angle:
        raise ValueError("Twist angle is too small to identify a rotation line.")
    if angle < 0:
        axis, angles, angle = -axis, -angles, -angle
    rotations = Rotation.from_rotvec(angles[:, None] * axis).as_matrix()
    matrix = np.eye(3)[None] - rotations
    right = poses[:, :3, 3] - np.einsum("nij,j->ni", rotations, poses[0, :3, 3])
    # Resolve the axis-point gauge by choosing its closest point to the initial TCP.
    origin = np.linalg.lstsq(
        np.concatenate((matrix.reshape(-1, 3), axis[None]), axis=0),
        np.concatenate((right.reshape(-1), [axis @ poses[0, :3, 3]])),
        rcond=None,
    )[0]
    predicted = origin + np.einsum("nij,j->ni", rotations, poses[0, :3, 3] - origin)
    error = float(np.sqrt(np.mean(np.sum((predicted - poses[:, :3, 3]) ** 2, axis=1))))
    return axis, origin, angle, error


def _phase_map(
    q_native: np.ndarray,
    native_lengths: dict[str, int],
    phases: list[dict[str, Any]],
    observations: np.ndarray,
    approach_anchor: tuple[int, int] | None = None,
    source_times: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if list(native_lengths) != [p["name"] for p in phases]:
        raise ValueError(
            f"Source phases must match native phases {list(native_lengths)}."
        )
    output = np.empty_like(observations, dtype=np.float64)
    timing = np.empty(len(observations))
    cursor = 0
    for phase in phases:
        count = native_lengths[phase["name"]]
        part = q_native[cursor : cursor + count]
        cursor += count
        start, stop = phase["start"], phase["stop"]
        if stop <= start:
            raise ValueError("Every source phase must contain a sample.")
        if source_times is not None:
            clock = source_times[start:stop]
            progress = (
                (clock - clock[0]) / (clock[-1] - clock[0])
                if len(clock) > 1
                else np.zeros(1)
            )
            native_clock = np.linspace(0, 1, len(part))
            output[start:stop] = np.column_stack(
                [np.interp(progress, native_clock, column) for column in part.T]
            )
            timing[start:stop] = progress
        elif phase["name"] == "approach" and approach_anchor is not None:
            source_anchor, native_anchor = approach_anchor
            if not start < source_anchor < stop or not 0 < native_anchor < count - 1:
                raise ValueError("Pre-grasp anchor must be inside its approach phase.")
            first, clock_a = align_joint_phase(
                part[: native_anchor + 1], observations[start : source_anchor + 1]
            )
            second, clock_b = align_joint_phase(
                part[native_anchor:], observations[source_anchor:stop]
            )
            output[start : source_anchor + 1], output[source_anchor:stop] = (
                first,
                second,
            )
            timing[start : source_anchor + 1] = (
                clock_a * native_anchor / max(1, count - 1)
            )
            timing[source_anchor:stop] = (
                native_anchor + clock_b * (count - 1 - native_anchor)
            ) / max(1, count - 1)
        else:
            output[start:stop], timing[start:stop] = align_joint_phase(
                part, observations[start:stop]
            )
    if cursor != len(q_native):
        raise ValueError("Native phase lengths do not cover the generated plan.")
    return output, timing


def fit_skill_segment(
    recording: JointRecording,
    engine: AtomicSkillEngine,
    *,
    skill_id: str,
    endpoints: dict[str, dict[str, str]],
    start: int,
    stop: int,
    acceleration_limits: np.ndarray,
    cfg: SkillFitCfg | None = None,
    phase_hints: list[dict[str, Any]] | None = None,
    scene_grasps: tuple[GraspGoal, ...] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Regenerate one segment using observed motion or supplied scene grasps.

    Only the native AtomicSkillEngine creates candidate joint motion. Source
    joints supply observations, initial seeds, phase clocks and outer boundary
    stencils. The returned reference is not a measured-state prediction.

    Args:
        recording: Explicitly timed, named source joints.
        engine: Engine bound to a one-row robot kinematics port.
        skill_id: pick_up, slide, twist or hand_over.
        endpoints: Existing explicit participant-to-control-part bindings.
        start: First included recording sample.
        stop: First excluded recording sample.
        acceleration_limits: Explicit per-joint acceleration caps.
        cfg: Numerical budgets and independent native/patched acceptance gates.
        phase_hints: Optional complete contiguous phase partition. Indices are
            relative to this segment, with half-open bounds.
        scene_grasps: Ranked geometry-qualified object grasps for a single-arm
            skill. Scene fitting regenerates the skill from these anchors and
            qualifies the modified trajectory, without requiring pointwise
            agreement with the noisy source. Omission retains motion-only fitting.

    Returns:
        Full-length original/native/patched arrays and fit metadata. Rejected
        fits retain their native candidate and leave patched_qpos unchanged.
    """
    cfg = SkillFitCfg() if cfg is None else cfg
    cfg.validate()
    cfg.__post_init__()
    if scene_grasps is not None and (not scene_grasps or skill_id == "hand_over"):
        raise ValueError(
            "Scene grasp fitting requires a single-arm skill and at least one valid object grasp."
        )
    if scene_grasps is not None:
        if len(scene_grasps) > cfg.max_candidates or any(
            not isinstance(g, GraspGoal)
            or not isinstance(g.grasp_xpos, torch.Tensor)
            or g.grasp_xpos.shape != (4, 4)
            or not isinstance(g.object_pose, torch.Tensor)
            or g.object_pose.shape != (4, 4)
            for g in scene_grasps
        ):
            raise ValueError(
                "Scene candidates must be explicit single-row object/TCP poses within max_candidates."
            )
    began = time.monotonic()
    if skill_id not in {"pick_up", "slide", "twist", "hand_over"}:
        raise ValueError("Unsupported reconstruction skill.")
    if tuple(engine.robot.joint_names) != recording.joint_names:
        raise ValueError("Recording must use the engine's exact named joint order.")
    if (
        not 0 <= start < stop <= len(recording.qpos)
        or not 12 <= stop - start <= cfg.max_samples
    ):
        raise ValueError("Invalid or oversized selected segment.")
    q = recording.qpos[start:stop]
    times = recording.timestamps[start:stop]
    robot = engine.robot
    device = engine.device
    hints = {} if phase_hints is None else {p["name"]: p for p in phase_hints}
    if phase_hints is not None and (
        not phase_hints
        or len(hints) != len(phase_hints)
        or phase_hints[0]["start"] != 0
        or phase_hints[-1]["stop"] != len(q)
        or any(
            type(p["start"]) is not int
            or type(p["stop"]) is not int
            or not 0 <= p["start"] < p["stop"] <= len(q)
            for p in phase_hints
        )
        or any(a["stop"] != b["start"] for a, b in zip(phase_hints, phase_hints[1:]))
    ):
        raise ValueError("Phase hints must be a complete contiguous segment partition.")
    participant_data = {}
    for role, ports in endpoints.items():
        arm, hand = ports["motion"], ports["grasp"]
        arm_ids, hand_ids = robot.get_joint_ids(arm), robot.get_joint_ids(hand)
        profile = engine.control_profiles[hand]
        opened = profile.commands[OPEN_COMMAND].positions
        closed = profile.commands[GRASP_COMMAND].positions
        opened = torch.as_tensor(opened).cpu().numpy().reshape(-1)
        closed = torch.as_tensor(closed).cpu().numpy().reshape(-1)
        with torch.no_grad():
            poses = (
                robot.compute_fk(
                    torch.as_tensor(q[:, arm_ids], device=device, dtype=torch.float32),
                    name=arm,
                    to_matrix=True,
                )
                .cpu()
                .numpy()
                .astype(np.float64)
            )
        closes, opens = _transitions(q[:, hand_ids], opened, closed)
        close_name = "pickup_close" if role == "source" else "close"
        open_name = (
            "release"
            if role == "source"
            else ("receive_release" if role == "destination" else "open")
        )
        if close_name in hints:
            closes = [(hints[close_name]["start"], hints[close_name]["stop"])]
        if open_name in hints:
            opens = [(hints[open_name]["start"], hints[open_name]["stop"])]
        participant_data[role] = (poses, closes, opens, arm_ids, hand_ids)

    params: dict[str, Any] = {
        "pose_origin": "scene_affordance" if scene_grasps is not None else "fk_derived"
    }
    contact_ranges: list[tuple[str, int, int]] = []

    def tensor(value: np.ndarray) -> torch.Tensor:
        return torch.tensor(value, device=device, dtype=torch.float32)

    def partition(boundaries: list[tuple[str, int]]) -> list[dict[str, Any]]:
        return [
            {"name": name, "start": left, "stop": right}
            for (name, left), (_, right) in zip(boundaries, boundaries[1:])
        ]

    if skill_id != "hand_over":
        if set(endpoints) != {"primary"}:
            raise ValueError("Single-arm skills require the primary participant.")
        poses, closes, opens, _, _ = participant_data["primary"]
        if len(closes) != 1:
            raise ValueError(
                "Expected one observable closure; select a complete skill or provide matching command data."
            )
        close_start, lift_start = closes[0]
        if scene_grasps is None and (
            np.max(
                np.linalg.norm(
                    poses[close_start:lift_start, :3, 3] - poses[close_start, :3, 3],
                    axis=1,
                )
            )
            > cfg.max_contact_error_m
            or np.max(_rot_error(poses[close_start:lift_start], poses[close_start]))
            > cfg.max_contact_rotation_rad
        ):
            raise ValueError(
                "The native skill requires a stationary arm during closure."
            )
        direction, pre_distance, pre_index = _approach(
            poses, close_start, relaxed=scene_grasps is not None
        )
        if "reach" in hints:
            pre_index = hints["reach"]["start"]
            offset = poses[close_start, :3, 3] - poses[pre_index, :3, 3]
            pre_distance = float(np.linalg.norm(offset))
            if pre_distance <= 1e-4:
                raise ValueError("Hinted pre-grasp displacement is not observable.")
            direction = offset / pre_distance
        observed_grasp = poses[close_start]
        grasp = (
            observed_grasp
            if scene_grasps is None
            else scene_grasps[0].grasp_xpos.detach().cpu().numpy()
        )
        close_count = lift_start - close_start
        if skill_id == "pick_up":
            lift = poses[-1, :3, 3] - observed_grasp[:3, 3]
            if lift[2] <= 0 or (
                scene_grasps is None
                and np.linalg.norm(lift[:2]) > cfg.max_contact_error_m
            ):
                raise ValueError("Pickup requires an observable world-Z lift.")
            if (
                scene_grasps is None
                and float(_rot_error(poses[-1], grasp)) > cfg.max_contact_rotation_rad
            ):
                raise ValueError("Pickup lift changes TCP orientation.")
            goal = (
                PickUpMotionGoal(tensor(grasp))
                if scene_grasps is None
                else scene_grasps[0]
            )
            options = PickUpOptions(
                lift_height=float(lift[2]),
                pre_grasp_distance=pre_distance,
                approach_direction=tensor(direction),
                hand_interp_steps=close_count,
            )
            phases = partition(
                [
                    ("approach", 0),
                    ("close", close_start),
                    ("lift", lift_start),
                    ("end", len(q)),
                ]
            )
            params.update(
                lift_height=float(lift[2]),
                pre_grasp_distance=pre_distance,
                approach_direction=direction.tolist(),
                grasp_xpos=grasp.tolist(),
            )
            contact_ranges = [("primary", close_start, len(q))]
        else:
            releases = [event for event in opens if event[0] >= lift_start]
            if len(releases) != 1:
                raise ValueError("Slide/Twist requires one observable release.")
            open_start, retract_start = releases[0]
            if skill_id == "slide":
                move = poses[open_start, :3, 3] - observed_grasp[:3, 3]
                distance = float(np.linalg.norm(move))
                if distance < 1e-4:
                    raise ValueError("Slide displacement is not observable.")
                rail = move / distance
                retract_distance = np.linalg.norm(
                    poses[-1, :3, 3] - poses[open_start, :3, 3]
                )
                mode = "push" if retract_distance > cfg.max_contact_error_m else "pull"
                axis = rail if mode == "push" else -rail
                projected = (
                    poses[lift_start:open_start, :3, 3] - observed_grasp[:3, 3]
                ) @ rail
                residual = (
                    poses[lift_start:open_start, :3, 3]
                    - observed_grasp[:3, 3]
                    - projected[:, None] * rail
                )
                if np.max(np.linalg.norm(residual, axis=1)) > cfg.max_contact_error_m:
                    raise ValueError("Slide contact motion is not a straight rail.")
                goal = SlideMotionGoal(tensor(grasp), tensor(axis))
                options = SlideOptions(
                    direction=mode,
                    translation_distance=distance,
                    approach_distance=pre_distance,
                    hand_interp_steps=close_count,
                )
                boundaries = [
                    ("approach", 0),
                    ("reach", pre_index),
                    ("close", close_start),
                    (mode, lift_start),
                    ("open", open_start),
                ]
                if mode == "push":
                    boundaries.append(("return", retract_start))
                phases = partition(boundaries + [("end", len(q))])
                params.update(
                    translation_axis=axis.tolist(),
                    translation_distance=distance,
                    direction=mode,
                    approach_distance=pre_distance,
                    grasp_xpos=grasp.tolist(),
                )
            else:
                axis, origin, angle, error = _twist_line(
                    poses[lift_start : open_start + 1], cfg.min_twist_angle_rad
                )
                if error > cfg.max_contact_error_m:
                    raise ValueError("Twist does not fit a rigid rotation line.")
                goal = TwistMotionGoal(tensor(grasp), tensor(axis), tuple(origin))
                options = TwistOptions(
                    twist_angle=angle,
                    pre_grasp_distance=pre_distance,
                    hand_interp_steps=close_count,
                    twist_waypoint_count=2,
                )
                phases = partition(
                    [
                        ("approach", 0),
                        ("reach", pre_index),
                        ("close", close_start),
                        ("twist", lift_start),
                        ("open", open_start),
                        ("retract", retract_start),
                        ("end", len(q)),
                    ]
                )
                params.update(
                    twist_axis=axis.tolist(),
                    axis_origin=origin.tolist(),
                    twist_angle=angle,
                    pre_grasp_distance=pre_distance,
                    grasp_xpos=grasp.tolist(),
                    axis_fit_rmse_m=error,
                    axis_point_convention="closest_to_initial_tcp",
                )
            contact_ranges = [("primary", close_start, open_start)]
    else:
        if set(endpoints) != {"source", "destination"}:
            raise ValueError(
                "Handover requires explicit source/destination participants."
            )
        source, source_closes, source_opens, source_ids, _ = participant_data["source"]
        receive, receive_closes, receive_opens, _, _ = participant_data["destination"]
        if len(receive_closes) != 1 or len(source_opens) != 1 or len(source_closes) > 1:
            raise ValueError(
                "Select one complete handover with observable hand events."
            )
        rc0, rc1 = receive_closes[0]
        so0, so1 = source_opens[0]
        if rc1 >= so0:
            raise ValueError("Handover needs a receiving hold before source release.")
        for observed in (source, receive):
            hold = observed[rc1 - 1 : so0 + 1]
            if (
                np.max(np.linalg.norm(hold[:, :3, 3] - hold[0, :3, 3], axis=1))
                > cfg.max_contact_error_m
                or np.max(_rot_error(hold, hold[0])) > cfg.max_contact_rotation_rad
            ):
                raise ValueError(
                    "Handover exchange requires stationary overlap anchors."
                )
        moving = (
            np.flatnonzero(
                np.max(np.abs(np.diff(q[:, source_ids], axis=0)), axis=1) > 1e-5
            )
            + 1
        )
        transfer_end = (
            hints["approach"]["start"]
            if "approach" in hints
            else int(max((i for i in moving if i < rc0), default=0)) + 1
        )
        retreat_end = (
            hints["place"]["start"]
            if "place" in hints
            else int(max((i for i in moving if i >= so1), default=so1)) + 1
        )
        if not transfer_end < rc0 or retreat_end >= len(q):
            raise ValueError(
                "Handover phase split needs explicit phase hints or stationary boundaries."
            )
        pickup = source[source_closes[0][0]] if source_closes else None
        placement = receive_opens[0] if len(receive_opens) == 1 else None
        goal = HandOverMotionGoal(
            tensor(source[rc1 - 1]),
            tensor(receive[rc1 - 1]),
            tensor(source[retreat_end - 1]),
            None if pickup is None else tensor(pickup),
            None if placement is None else tensor(receive[placement[0]]),
            None if placement is None else tensor(receive[-1]),
        )
        options = HandOverOptions(
            arm_selection="bound",
            release_at_target=placement is not None,
            hand_interp_steps=rc1 - rc0,
            hold_steps=so0 - rc1,
            retreat_steps=max(3, retreat_end - so1),
        )
        boundaries = []
        if source_closes:
            sc0, sc1 = source_closes[0]
            boundaries.extend([("pickup_approach", 0), ("pickup_close", sc0)])
            transfer_start = sc1
        else:
            transfer_start = 0
        boundaries.extend(
            [
                ("transfer", transfer_start),
                ("approach", transfer_end),
                ("close", rc0),
                ("hold", rc1),
                ("release", so0),
                ("retreat", so1),
            ]
        )
        if placement:
            boundaries.extend(
                [
                    ("place", retreat_end),
                    ("receive_release", placement[0]),
                    ("receive_retreat", placement[1]),
                ]
            )
        phases = partition(boundaries + [("end", len(q))])
        contact_ranges = [
            ("source", source_closes[0][0] if source_closes else 0, so0),
            ("destination", rc0, placement[0] if placement else len(q)),
        ]
        params.update(
            source_exchange=source[rc1 - 1].tolist(),
            destination_exchange=receive[rc1 - 1].tolist(),
            relative_exchange=(
                np.linalg.inv(source[rc1 - 1]) @ receive[rc1 - 1]
            ).tolist(),
            source_retreat=source[retreat_end - 1].tolist(),
        )

    if phase_hints is not None:
        if [p["name"] for p in phase_hints] != [p["name"] for p in phases]:
            raise ValueError(
                "Phase hints must name the complete native phase sequence."
            )
        phases = [dict(p) for p in phase_hints]
    if (
        phases[0]["start"] != 0
        or phases[-1]["stop"] != len(q)
        or any(
            type(p["start"]) is not int
            or type(p["stop"]) is not int
            or p["stop"] <= p["start"]
            for p in phases
        )
        or any(a["stop"] != b["start"] for a, b in zip(phases, phases[1:]))
    ):
        raise ValueError("Phases must be a complete nonempty contiguous partition.")
    context = engine.initial_context(control_dt=cfg.control_dt)
    context = replace(
        context,
        robot=RobotObservation(
            timestamp=0,
            qpos=tensor(q[0])[None],
            qvel=torch.zeros_like(tensor(q[0])[None]),
        ),
    )
    if context.batch_size != 1:
        raise ValueError("Skill reconstruction currently requires B=1.")
    # Native timing remains inspectable; phasewise mapping has its own fixed
    # source clock and all final derivative checks occur after that mapping.
    policy = MotionPolicy(
        strategy="motion_gen" if skill_id == "pick_up" else "ik_interp",
        sample_count=max(len(q), 80),
        acceleration_limit=0.5,
    )
    owned = sorted(
        {j for data in participant_data.values() for ids in data[3:] for j in ids}
    )
    editable = tuple(owned)
    untouched = [i for i in range(q.shape[1]) if i not in editable]
    limits = robot.get_qpos_limits()[0].cpu().numpy()
    velocity = robot.get_qvel_limits()[0].cpu().numpy()
    acceleration = np.asarray(acceleration_limits, dtype=np.float64)

    source_phases = [dict(p) for p in phases]
    phase_options = [phases]
    if scene_grasps is not None and skill_id == "pick_up" and phase_hints is None:
        # Only the outer clock/boundaries are fixed for scene reconstruction.
        # A changed grasp may need more time to connect to the recorded end.
        # The fitted command may open wider than the observed grasp. Allocate
        # enough ticks to close at the same velocity and acceleration limits.
        # Explicit phase hints remain authoritative.
        closing = lift_start - close_start
        hand = endpoints["primary"]["grasp"]
        hand_ids = participant_data["primary"][4]
        hand_profile = engine.control_profiles[hand]
        travel = (
            torch.as_tensor(hand_profile.commands[OPEN_COMMAND].positions).cpu().numpy()
            - torch.as_tensor(hand_profile.commands[GRASP_COMMAND].positions)
            .cpu()
            .numpy()
        )
        source_dt = float(np.min(np.diff(times)))
        max_step = np.minimum(
            velocity[hand_ids] * source_dt,
            acceleration[hand_ids] * source_dt**2,
        )
        closing = max(closing, int(np.ceil(np.max(np.abs(travel) / max_step))) + 1)
        free = len(q) - closing
        if free >= 4:
            native_max_step = np.minimum(
                velocity[hand_ids] * cfg.control_dt,
                acceleration[hand_ids] * cfg.control_dt**2,
            )
            native_closing = int(np.ceil(np.max(np.abs(travel) / native_max_step))) + 1
            options = replace(options, hand_interp_steps=max(closing, native_closing))
            for fraction in (0.5, 0.45, 0.4, 0.55, 0.6):
                before = int(round(free * fraction))
                alternative = [
                    dict(name="approach", start=0, stop=before),
                    dict(name="close", start=before, stop=before + closing),
                    dict(name="lift", start=before + closing, stop=len(q)),
                ]
                if alternative not in phase_options:
                    phase_options.append(alternative)

    def connect_scene(
        values: np.ndarray, fit_phases: list[dict[str, Any]]
    ) -> np.ndarray:
        first_contact = next(p["start"] for p in fit_phases if p["name"] == "close")
        last_contact = (
            next(p["stop"] for p in fit_phases if p["name"] == "close")
            if skill_id == "pick_up"
            else next(p["start"] for p in fit_phases if p["name"] == "open")
        )
        return _connect_joint_segment(
            recording.qpos,
            values,
            recording.timestamps,
            start=start,
            stop=stop,
            joint_indices=editable,
            blend_samples=cfg.blend_samples,
            protected=(first_contact, last_contact),
            velocity_limits=velocity,
            acceleration_limits=acceleration,
        )

    def qualify_scene(values: np.ndarray) -> dict[str, object]:
        return _replacement_diagnostics(
            recording.qpos,
            values,
            recording.timestamps,
            lower=limits[:, 0],
            upper=limits[:, 1],
            velocity_limits=velocity,
            acceleration_limits=acceleration,
        )

    candidates = []
    candidate_checks = []
    attempts = (
        len(scene_grasps)
        if scene_grasps is not None
        else (cfg.max_candidates if skill_id == "pick_up" else 1)
    )
    for candidate in range(attempts):
        if time.monotonic() - began > cfg.max_seconds:
            break
        distance = (
            pre_distance
            + (0.0, -0.005, 0.005, -0.01, 0.01, -0.02, 0.02, -0.03, 0.03)[candidate]
            if skill_id == "pick_up" and scene_grasps is None
            else None
        )
        trial = (
            replace(options, pre_grasp_distance=max(0.0001, distance))
            if distance is not None
            else options
        )
        trial_goal = goal
        if scene_grasps is not None:
            selected = scene_grasps[candidate]
            if skill_id == "pick_up":
                trial_goal = selected
                trial = replace(trial, approach_direction=selected.grasp_xpos[:3, 2])
            else:
                trial_goal = replace(goal, grasp_xpos=selected.grasp_xpos)
        invocation = engine.make_invocation(
            skill_id,
            trial_goal,
            control_parts=endpoints,
            motion_policy=policy,
            skill_options=trial,
            recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
        )
        plan = engine.plan(invocation, context)
        if not bool(plan.plan_success.all()):
            candidate_checks.append({"rank": candidate, "plan_success": False})
            continue
        native = plan.joint_trajectory.positions[0].detach().cpu().numpy()
        lengths = {p.name: p.stop - p.start for p in plan.segments}
        anchor = None
        if skill_id == "pick_up" and scene_grasps is None:
            with torch.no_grad():
                approach_fk = (
                    robot.compute_fk(
                        tensor(
                            native[
                                : lengths["approach"], participant_data["primary"][3]
                            ]
                        ),
                        name=endpoints["primary"]["motion"],
                        to_matrix=True,
                    )
                    .cpu()
                    .numpy()
                )
            target_pre = grasp[:3, 3] - direction * trial.pre_grasp_distance
            native_pre = int(
                np.argmin(np.linalg.norm(approach_fk[:, :3, 3] - target_pre, axis=1))
            )
            anchor = (
                (pre_index, native_pre) if pre_index > 0 and native_pre > 0 else None
            )
        selected_trial = None
        best_penalty = float("inf")
        for fit_phases in phase_options:
            mapped, timing = _phase_map(
                native,
                lengths,
                fit_phases,
                q,
                anchor,
                source_times=times if scene_grasps is not None else None,
            )
            mapped[:, untouched] = q[:, untouched]
            score = float(np.sqrt(np.mean((mapped[:, owned] - q[:, owned]) ** 2)))
            check = None
            if scene_grasps is not None:
                try:
                    connected = connect_scene(mapped, fit_phases)
                except ValueError as error:
                    candidate_checks.append(
                        {
                            "rank": candidate,
                            "plan_success": True,
                            "phases": fit_phases,
                            "splice_error": str(error),
                        }
                    )
                    continue
                check = qualify_scene(connected)
            qualifies = check is None or bool(check["accepted"])
            penalty = (
                0.0
                if check is None
                else max(
                    check["velocity_ratio"],
                    check["acceleration_ratio"],
                    2.0 if check["position_violations"] else 0.0,
                )
            )
            if qualifies or selected_trial is None or penalty < best_penalty:
                # Keep one schedule's arrays rather than a path per trial.
                selected_trial = (
                    score,
                    mapped,
                    native,
                    lengths,
                    trial,
                    timing,
                    trial_goal,
                    candidate,
                    qualifies,
                    fit_phases,
                )
                best_penalty = penalty
            if check is not None:
                candidate_checks.append(
                    {
                        "rank": candidate,
                        "plan_success": True,
                        "phases": fit_phases,
                        "limits": check,
                    }
                )
            if qualifies or time.monotonic() - began > cfg.max_seconds:
                break
        if selected_trial is None:
            continue
        qualifies = selected_trial[8]
        candidates.append(selected_trial)
        if scene_grasps is not None and qualifies:
            # Candidate order is proximity to the real grasp, independent of
            # source joint RMSE. Keep the closest fully qualified replacement.
            break
    if not candidates:
        raise ValueError("Native skill generation failed within the fitting budget.")
    (
        score,
        mapped,
        raw_native,
        lengths,
        selected_options,
        timing,
        goal,
        selected_index,
        _,
        phases,
    ) = min(
        candidates,
        key=(
            (lambda item: item[0])
            if scene_grasps is None
            else (lambda item: (not item[8], item[7]))
        ),
    )
    if skill_id == "pick_up":
        params["pre_grasp_distance"] = selected_options.pre_grasp_distance
    # Every non-participant column stays observed, including passive/mimic state.
    candidate_full = recording.qpos.copy()
    candidate_full[start:stop] = mapped
    if scene_grasps is None:
        patched = splice_joint_segment(
            recording.qpos,
            mapped,
            recording.timestamps,
            start=start,
            stop=stop,
            joint_indices=editable,
            blend_samples=cfg.blend_samples,
            anchors=tuple(start + p["start"] for p in phases[1:]),
        )
    else:
        patched = connect_scene(mapped, phases)
        params.update(
            grasp_xpos=scene_grasps[selected_index].grasp_xpos.detach().cpu().tolist(),
            object_pose=scene_grasps[selected_index]
            .object_pose.detach()
            .cpu()
            .tolist(),
            object_id=scene_grasps[selected_index].semantics.entity_id,
            grasp_rotation_error_rad=float(
                _rot_error(
                    scene_grasps[selected_index].grasp_xpos.detach().cpu().numpy(),
                    observed_grasp,
                )
            ),
        )
    errors = {}
    failures = []
    for role, (observed, _, _, arm_ids, _) in participant_data.items():

        def fk(values: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return (
                    robot.compute_fk(
                        tensor(values[:, arm_ids]),
                        name=endpoints[role]["motion"],
                        to_matrix=True,
                    )
                    .cpu()
                    .numpy()
                )

        native_tcp, patched_tcp = fk(mapped), fk(patched[start:stop])
        position = np.linalg.norm(native_tcp[:, :3, 3] - observed[:, :3, 3], axis=1)
        rotation = _rot_error(native_tcp, observed)
        errors[role] = {
            "native_tcp_rmse_m": float(np.sqrt(np.mean(position**2))),
            "native_rotation_rmse_rad": float(np.sqrt(np.mean(rotation**2))),
        }
        if scene_grasps is None and (
            errors[role]["native_tcp_rmse_m"] > cfg.max_tcp_rmse_m
            or errors[role]["native_rotation_rmse_rad"] > cfg.max_rotation_rmse_rad
        ):
            failures.append(f"{role}: native TCP reconstruction exceeds tolerance")
        for contact_role, a, b in contact_ranges:
            if scene_grasps is not None:
                continue
            if contact_role == role:
                if (
                    position[a:b].max() > cfg.max_contact_error_m
                    or rotation[a:b].max() > cfg.max_contact_rotation_rad
                ):
                    failures.append(
                        f"{role}: native contact path exceeds observation tolerance"
                    )
                correction = np.linalg.norm(
                    patched_tcp[a:b, :3, 3] - native_tcp[a:b, :3, 3], axis=1
                )
                correction_rotation = _rot_error(patched_tcp[a:b], native_tcp[a:b])
                if (
                    correction.max() > cfg.max_contact_error_m
                    or correction_rotation.max() > cfg.max_contact_rotation_rad
                ):
                    failures.append(
                        f"{role}: boundary correction changes protected contact motion"
                    )
    if scene_grasps is None and score > cfg.max_joint_rmse:
        failures.append("native joint RMSE exceeds tolerance")
    diagnostics = joint_path_diagnostics(
        patched,
        recording.timestamps,
        lower=limits[:, 0],
        upper=limits[:, 1],
        velocity_limits=velocity,
        acceleration_limits=acceleration,
    )
    source_diagnostics = None
    if scene_grasps is not None:
        source_diagnostics = joint_path_diagnostics(
            recording.qpos,
            recording.timestamps,
            lower=limits[:, 0],
            upper=limits[:, 1],
            velocity_limits=velocity,
            acceleration_limits=acceleration,
        )
        diagnostics = qualify_scene(patched)
    if not diagnostics["accepted"]:
        failures.append("patched path exceeds joint limits")
    accepted = not failures

    def serializable(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, dict):
            return {k: serializable(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [serializable(v) for v in value]
        return value

    report = {
        "schema_version": 1,
        "skill_id": skill_id,
        "accepted": accepted,
        "failures": failures,
        "parameters": params,
        "phases": phases,
        "source_phases": source_phases,
        "native_phase_lengths": lengths,
        "native_joint_rmse": score,
        "native_options": serializable(asdict(selected_options)),
        "native_goal": (
            serializable(asdict(goal))
            if scene_grasps is None or skill_id != "pick_up"
            else {
                "object_id": params["object_id"],
                "object_pose": params["object_pose"],
                "grasp_xpos": params["grasp_xpos"],
            }
        ),
        "initial_qpos": q[0].tolist(),
        "algorithm_revision": 1 if scene_grasps is None else 3,
        "per_joint_native_rmse": np.sqrt(np.mean((mapped - q) ** 2, axis=0)).tolist(),
        "time_mapping": (
            "phasewise_monotone_native_path_projection"
            if scene_grasps is None
            else "phasewise_physical_clock"
        ),
        "native_motion_policy": {
            "strategy": policy.strategy,
            "sample_count": policy.sample_count,
            "acceleration_limit": policy.acceleration_limit,
            "control_dt": cfg.control_dt,
        },
        "patched_joint_rmse": float(
            np.sqrt(np.mean((patched[start:stop, owned] - q[:, owned]) ** 2))
        ),
        "tcp_errors": errors,
        "limits": diagnostics,
        "source_limits": source_diagnostics,
        "selected_grasp_rank": selected_index if scene_grasps is not None else None,
        "start": start,
        "stop": stop,
        "editable_joints": owned,
        "qpos_semantics": recording.semantics,
        "output_semantics": "design_reference",
        "physical_success": "unknown",
        "collision_evidence": "unverified",
        "fit_cfg": asdict(cfg),
        "candidate_count": len(candidates),
        "candidate_checks": candidate_checks,
        "elapsed_seconds": time.monotonic() - began,
        "joint_names": list(recording.joint_names),
    }
    return {
        "timestamps": recording.timestamps.copy(),
        "original_qpos": recording.qpos.copy(),
        "native_qpos": candidate_full,
        "patched_qpos": patched if accepted else recording.qpos.copy(),
        "proposed_qpos": patched,
        "native_phase_qpos": raw_native,
        "phase_progress": timing,
        "modified_mask": (
            (patched != recording.qpos)
            if accepted
            else np.zeros_like(patched, dtype=bool)
        ),
    }, report
