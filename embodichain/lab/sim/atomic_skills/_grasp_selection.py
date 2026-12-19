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

"""Select physically labelled TCPs in bounded, row-local IK batches."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import torch

from embodichain.lab.sim.affordance.grasp.cache import (
    RankedGrasps,
    ValidatedGraspCache,
    _is_grasp_cache,
    validated_label_provider,
)
from embodichain.lab.sim.affordance.grasp.config import _tcp_approach_min_cosine

from embodichain.lab.sim.affordance.sampling import (
    AffordancePoseCandidates,
    AffordanceSample,
    AffordanceSamplingContext,
    _sample_pose_candidates_with_ids,
)

if TYPE_CHECKING:
    from embodichain.lab.sim.objects import Robot
    from embodichain.toolkits.graspkit.pg_grasp import GraspPoseGenerator
    from embodichain.lab.sim.affordance.interactions import AntipodalAffordance
    from .core import AtomicSkill
    from .bindings import EndpointBinding
    from .invocation import ResolvedSkillRequest
    from .state import PlanningContext
    from .primitives.pick_up import PickUpOptions

__all__ = []

SAMPLED_GRASP_SKILLS = frozenset(
    {"pick_up", "axis_align", "hand_over", "slide", "open_door", "coordinated_pickment"}
)


def pickup_adjustment(options: PickUpOptions) -> dict:
    """Describe optional TCP changes which must precede physical validation."""
    adjustment = {}
    if options.grasp_variant != "closest":
        adjustment["mirrored"] = options.grasp_variant == "mirrored"
    if options.rotate_upright:
        adjustment.update(
            rotate_upright=options.rotate_upright,
            upright_axis=(
                options.obj_upright_direction.tolist()
                if options.obj_upright_direction is not None
                else [0, 0, 1]
            ),
        )
    calibration = options.grasp_frame_to_eef
    if not torch.equal(calibration, torch.eye(4).to(calibration)):
        adjustment["grasp_frame_to_eef"] = calibration.tolist()
    return adjustment


def handover_adjustment(retract: float) -> dict | None:
    """Convert the handover approach-axis offset to a physical TCP adjustment."""
    return {"retract": retract} if retract else None


def grasp_commands(
    endpoint: EndpointBinding,
    *,
    num_envs: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the open/grasp pair from an endpoint after invocation overrides."""
    return (
        endpoint.joint_positions("open", num_envs=num_envs, device=device, dtype=dtype),
        endpoint.joint_positions(
            "grasp", num_envs=num_envs, device=device, dtype=dtype
        ),
    )


@dataclass
class _GraspApproach:
    """Unit directions in the world or target link frame for one preview."""

    directions: torch.Tensor
    tcp_tolerance_deg: float | None
    link_local: bool = False


def _preview_approaches(
    skill: AtomicSkill,
    request: ResolvedSkillRequest,
    context: PlanningContext,
    endpoints: Iterable[EndpointBinding],
    *,
    handover_from_held: bool,
) -> dict[str, _GraspApproach]:
    """Read invocation-owned approach settings while the discovery world is live."""
    from .primitives.coordinated_pickment import CoordinatedPickment
    from .primitives.hand_over import HandOver
    from .primitives.open_door import OpenDoor

    options = request.skill_options
    if request.skill_id == "hand_over":
        if not isinstance(skill, HandOver):
            raise TypeError("Expected the mounted HandOver planner for grasp preview")
        resolved = skill._preview_grasp_approaches(
            request, context, from_held=handover_from_held
        )
        return {
            hand: _GraspApproach(direction.detach().cpu(), tolerance)
            for hand, (direction, tolerance) in resolved.items()
        }

    tolerance = None
    link_local = request.skill_id in {"slide", "open_door"}
    if link_local:
        affordance = request.goal.semantics.affordance
        direction = (
            affordance.translation_axis
            if request.skill_id == "slide"
            else OpenDoor._approach_direction_local(affordance)
        )
    elif request.skill_id == "coordinated_pickment":
        if not isinstance(skill, CoordinatedPickment):
            raise TypeError(
                "Expected the mounted CoordinatedPickment planner for grasp preview"
            )
        pose = skill._resolve_object_initial_pose(request.goal, context)
        direction = torch.stack(
            skill._candidate_approach_directions(
                request.goal.semantics.affordance,
                pose,
                torch.nn.functional.normalize(
                    options.left_to_right_arm_direction.to(pose), dim=0
                ),
                requested=options.approach_direction.to(pose),
            )
        )
    else:
        direction = options.approach_direction
        if request.skill_id in {"pick_up", "axis_align"}:
            tolerance = math.degrees(options.approach_alignment_max_angle)
    direction = torch.nn.functional.normalize(
        direction.detach().cpu().float().reshape(-1, 3), dim=-1
    )
    approach = _GraspApproach(direction, tolerance, link_local=link_local)
    return {
        endpoint.target.target_id: approach
        for endpoint in endpoints
        if endpoint.endpoint_id == "grasp"
    }


@dataclass
class _GraspLabelInput:
    """Mounted hand, scaled target and distinct execution command pairs for a call."""

    hand: str
    target: str
    cache: ValidatedGraspCache
    affordance: AntipodalAffordance
    commands: torch.Tensor
    pose_adjustment: dict | None
    approach: _GraspApproach | None = None

    def prepare(self, output_dir: Path | None) -> tuple[Path, ...]:
        return tuple(
            self.cache.precompute(
                self.affordance.mesh_vertices,
                self.affordance.mesh_triangles,
                self.affordance.validation_attrs,
                hand_commands=(opened, closed),
                pose_adjustment=self.pose_adjustment,
                output_dir=output_dir,
            )
            for opened, closed in self.commands
        )


def prepare_grasp_request(
    request: ResolvedSkillRequest,
    generators: Mapping[str, GraspPoseGenerator],
    context: PlanningContext,
    *,
    output_dir: Path | None = None,
    require_all_hands: bool = False,
    handover_from_held: bool = False,
    recorded_hand: bool = False,
) -> dict[str, tuple[Path, ...]]:
    """Prepare the physical labels read when planning this resolved invocation.

    Args:
        request: Snapshot returned by the owning engine's ``resolve`` method.
        generators: Mounted grasp services keyed by target ID. Hosts may select
            a subset of hands to prepare.
        context: Planning batch defining command row count, dtype and device.
        output_dir: Optional external directory for keyed compact label files.
        require_all_hands: Require a generator for each sampled grasp endpoint
            when preparing a complete deployment.
        handover_from_held: Prepare only the receiving grasp for a HandOver
            that continues a verified source hold.
        recorded_hand: Use fixed validation for PickUp refinement when the
            nominal source preserves recorded finger commands.

    Returns:
        Cache paths per hand, one for each distinct effective open/grasp pair.
        Skills and goals that bypass sampled physical labels return an empty mapping.
    """
    return {
        source.hand: source.prepare(output_dir)
        for source in _grasp_label_inputs(
            request,
            generators,
            context,
            require_all_hands=require_all_hands,
            handover_from_held=handover_from_held,
            recorded_hand=recorded_hand,
        )
    }


def _grasp_label_inputs(
    request: ResolvedSkillRequest,
    generators: Mapping[str, GraspPoseGenerator],
    context: PlanningContext,
    *,
    require_all_hands: bool,
    handover_from_held: bool,
    recorded_hand: bool = False,
    preview_skill: AtomicSkill | None = None,
) -> Iterator[_GraspLabelInput]:
    from embodichain.lab.sim.affordance import AntipodalAffordance

    if request.skill_id not in SAMPLED_GRASP_SKILLS:
        return
    goal, options = request.goal, request.skill_options
    affordance = getattr(getattr(goal, "semantics", None), "affordance", None)
    if (
        not isinstance(affordance, AntipodalAffordance)
        or getattr(goal, "grasp_xpos", None) is not None
    ):
        return
    endpoints = request.binding.endpoints
    adjustment = None
    if request.skill_id == "pick_up":
        if options.fixed_object_to_eef is not None:
            return
        adjustment = pickup_adjustment(options)
    elif request.skill_id == "axis_align" and affordance.pick_object_to_eef is not None:
        return
    elif request.skill_id == "hand_over":
        adjustment = handover_adjustment(options.grasp_retract_distance)
        if handover_from_held:
            if affordance.receive_object_to_eef is not None:
                return
            endpoints = (request.binding.endpoint("destination", "grasp"),)
        elif (
            options.arm_selection == "bound"
            and affordance.receive_object_to_eef is not None
        ):
            endpoints = (request.binding.endpoint("source", "grasp"),)
    elif (
        request.skill_id == "coordinated_pickment"
        and options.paired_object_to_eef is not None
    ):
        return

    dtype = (
        torch.float32
        if request.skill_id in {"hand_over", "coordinated_pickment"}
        else context.robot.qpos.dtype
    )
    approaches = None
    for endpoint in endpoints:
        if endpoint.endpoint_id != "grasp":
            continue
        part = endpoint.target.target_id
        if require_all_hands and part not in generators:
            raise KeyError(
                f"No grasp-pose generator is installed for endpoint target {part!r}."
            )
        cache = validated_label_provider(
            generators.get(part),
            fixed_grasp=(recorded_hand and request.skill_id == "pick_up")
            or "grasp" in endpoint.overridden_commands,
        )
        if isinstance(cache, ValidatedGraspCache):
            commands = grasp_commands(
                endpoint,
                num_envs=context.batch_size,
                device=context.robot.qpos.device,
                dtype=dtype,
            )
            pairs = torch.stack(commands, dim=1).detach().cpu().unique(dim=0)
            if preview_skill is not None and approaches is None:
                approaches = _preview_approaches(
                    preview_skill,
                    request,
                    context,
                    endpoints,
                    handover_from_held=handover_from_held,
                )
            yield _GraspLabelInput(
                part,
                goal.semantics.entity_id,
                cache,
                affordance,
                pairs,
                adjustment,
                approaches[part] if approaches is not None else None,
            )


_LABEL_CHUNK_SIZE = 50


def external_label_direction(
    provider: Callable, direction: torch.Tensor
) -> torch.Tensor | None:
    """Supply the live direction for filtering labels from external providers."""
    return None if _is_grasp_cache(provider) else direction


def _filter_external_grasp_labels(
    local: torch.Tensor,
    order: torch.Tensor,
    object_pose: torch.Tensor,
    approach_direction: torch.Tensor,
    tcp_tolerance_deg: float | None = None,
) -> torch.Tensor:
    """Mask out-of-cone labels in the provider's original groups before bounded IK."""
    if not len(local) or not order.numel():
        return order
    groups = order.unsqueeze(-1) if order.ndim == 2 else order
    direction = torch.nn.functional.normalize(
        approach_direction.to(object_pose).expand(len(object_pose), 3), dim=-1
    )
    local_direction = (direction[:, None] @ object_pose[:, :3, :3]).squeeze(1)
    tcp_z = torch.nn.functional.normalize(local[:, :3, 2], dim=-1)
    alignment = torch.einsum(
        "bgsi,bi->bgs", tcp_z[groups.clamp_min(0)], local_direction
    )
    valid = (groups >= 0) & (alignment >= _tcp_approach_min_cosine(tcp_tolerance_deg))
    # Compact surviving groups before bounded IK, preserving provider and side order.
    order_by_validity = (
        valid.any(dim=-1).int().argsort(dim=1, descending=True, stable=True)
    )
    filtered = groups.masked_fill(~valid, -1).gather(
        1, order_by_validity.unsqueeze(-1).expand_as(groups)
    )
    return filtered.squeeze(-1) if order.ndim == 2 else filtered


def _reachable_label_groups(
    local: torch.Tensor,
    order: torch.Tensor,
    object_pose: torch.Tensor,
    capacity: int,
    feasible: Callable[
        [torch.Tensor], torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ],
    reference_xy: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Keep the first reachable groups, preferring those with a reachable near roll.

    When ``feasible`` also returns the joint travel of the TCPs it screened, that
    travel is kept for the same group sides (``inf`` where unreachable); otherwise
    the fourth result is ``None``.
    """
    batch, group_count, side_count = order.shape
    ranks = order.new_full((batch, capacity), -1)
    ids = order.new_full((batch, capacity, side_count), -1)
    poses = torch.eye(4).to(object_pose).repeat(batch, capacity, side_count, 1, 1)
    screened = None
    if not len(local) or not group_count:
        return ranks, ids, poses, screened
    # Rows may have different lengths, or a missing group before a valid one.
    group_indices = torch.arange(group_count, device=order.device)
    present = order >= 0
    last = torch.where(present.any(-1), group_indices, -1).amax(1)
    if (last < 0).all():
        return ranks, ids, poses, screened
    rows = torch.arange(batch, device=order.device)[:, None]
    chunk = _LABEL_CHUNK_SIZE // side_count
    near = present
    if reference_xy is not None:
        near = torch.empty_like(present)
        local_xy = local[:, :3, :2].to(reference_xy)
        for offset in range(0, group_count, chunk):
            block = order[:, offset : offset + chunk]
            # A half-turn negates the two lateral TCP axes. Score only the IDs
            # of this row's command group, retaining ties at the hemisphere boundary.
            score = torch.einsum(
                "bij,bgsij->bgs", reference_xy, local_xy[block.clamp_min(0)]
            )
            near[:, offset : offset + block.size(1)] = (block >= 0) & (score >= -1e-6)
    last_near = torch.where(near.any(-1), group_indices, -1).amax(1)
    missing = 2 * group_count
    priority = torch.full_like(ranks, missing)
    for offset in range(0, group_count, chunk):
        block = order[:, offset : offset + chunk]
        world = object_pose[:, None, None] @ local[block.clamp_min(0)]
        result = feasible(world.flatten(1, 2))
        travel = None
        if isinstance(result, tuple):
            result, travel = result
        ok = (block >= 0) & result.reshape_as(block)
        # Keep the provider's grasp order within each tier. A far-only group
        # stays available if all nearer orientations fail validation or IK.
        end = offset + chunk
        near_ok = (near[:, offset:end] & ok).any(-1)
        scores = group_indices[offset:end] + (~near_ok).long() * group_count
        scores = scores.masked_fill(~ok.any(-1), missing)
        priority, keep = torch.cat((priority, scores), dim=1).topk(
            capacity, dim=1, largest=False, sorted=True
        )
        ids = torch.cat((ids, block.masked_fill(~ok, -1)), dim=1)[rows, keep]
        if travel is not None:
            if screened is None:
                screened = torch.full(ids.shape, torch.inf).to(poses)
            travel = travel.reshape(block.shape).to(poses)
            travel = travel.masked_fill(~ok | ~torch.isfinite(travel), torch.inf)
            screened = torch.cat((screened, travel), dim=1)[rows, keep]
        worst = priority[:, -1]
        if (
            (worst < group_count)
            | ((worst < missing) & (last_near < end))
            | (last < end)
        ).all():
            break
    ranks = (priority % group_count).masked_fill(priority == missing, -1)
    world = object_pose[:, None, None] @ local[ids.clamp_min(0)]
    poses = torch.where((ids >= 0)[..., None, None], world, poses)
    return ranks, ids, poses, screened


def _label_motion_cost(
    poses: torch.Tensor, evaluate: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """Evaluate joint travel with at most one IK block of TCPs per call."""
    blocks = poses.flatten(1, 2).split(_LABEL_CHUNK_SIZE, dim=1)
    cost = torch.cat([evaluate(block) for block in blocks], dim=1).to(poses)
    cost = cost.reshape(poses.shape[:3])
    return cost.masked_fill(~torch.isfinite(cost), torch.inf)


def tcp_approach_alignment(
    poses: torch.Tensor, direction: torch.Tensor
) -> torch.Tensor:
    """Cosine between each final TCP +Z and its requested world direction."""
    tcp_z = torch.nn.functional.normalize(poses[..., :3, 2], dim=-1)
    direction = torch.nn.functional.normalize(direction.to(tcp_z), dim=-1)
    if direction.ndim == 2:
        direction = direction.reshape(direction.shape[0], *([1] * (tcp_z.ndim - 2)), 3)
    return (tcp_z * direction).sum(dim=-1)


def motion_ranked_costs(
    costs: torch.Tensor,
    eligible: torch.Tensor,
    shortlist: torch.Tensor,
    travel: torch.Tensor,
) -> torch.Tensor:
    """Costs that put the shortlisted candidates in joint-travel order ahead of the rest.

    Eligible candidates are ordered in three groups: shortlisted ones with a finite
    ``travel`` (by travel), shortlisted ones whose travel is not finite, then the other
    eligible ones. Within a group and for equal travel, ``costs`` decides, then the
    candidate index. Each eligible candidate gets its position in this order as cost, so
    the order does not depend on the travel's scale; ineligible candidates keep
    ``costs``. All tensors are ``(B, N)``.
    """
    base = costs.masked_fill(~eligible, torch.inf).argsort(dim=1, stable=True)
    position = torch.arange(costs.shape[1], device=costs.device).expand_as(base)
    reachable = eligible.gather(1, base)
    listed = reachable & shortlist.gather(1, base)
    step = travel.to(costs.dtype).gather(1, base)
    measured = listed & torch.isfinite(step)
    group = torch.where(
        measured, 0, torch.where(listed, 1, torch.where(reachable, 2, 3))
    )
    by_travel = torch.where(measured, step, torch.zeros_like(step)).argsort(
        dim=1, stable=True
    )
    order = base.gather(1, by_travel)
    order = order.gather(1, group.gather(1, by_travel).argsort(dim=1, stable=True))
    rank = torch.empty_like(order)
    rank.scatter_(1, order, position)
    return torch.where(eligible, rank.to(costs.dtype), costs)


def _preferred_label_sides(
    ids: torch.Tensor,
    poses: torch.Tensor,
    reference_pose: torch.Tensor | None,
    tie_break_cost: Callable[[torch.Tensor], torch.Tensor] | None,
    travel: torch.Tensor | None,
    side_motion_cost: Callable[[torch.Tensor], torch.Tensor] | None,
    screened: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compare certified sides within each group, independently of other groups.

    ``screened`` is the joint travel recorded while screening the groups; when given,
    it is used instead of calling ``tie_break_cost`` or ``side_motion_cost``.
    """
    sides = torch.zeros_like(ids[..., 0])
    if ids.shape[-1] == 1:
        return sides
    both = (ids >= 0).all(-1)
    mirrored = ids[..., 0] < 0
    if travel is not None:
        prefix = travel.shape[1]
        mirrored[:, :prefix] |= both[:, :prefix] & (travel[..., 1] < travel[..., 0])
        # Reuse the shortlist's travel values for side selection.
        both = both[:, prefix:]
        poses = poses[:, prefix:]
        if screened is not None:
            screened = screened[:, prefix:]
        remaining = mirrored[:, prefix:]
        tie_break_cost = None
    else:
        remaining = mirrored
    compare = both
    evaluate = side_motion_cost
    if evaluate is None and reference_pose is not None and both.any():
        # abs(q . q_ref) gives the same angle for either quaternion sign, and
        # remains well conditioned when both rotations are near a half-turn.
        from embodichain.utils.math import quat_from_matrix

        reference = quat_from_matrix(reference_pose.to(poses)[:, :3, :3])
        rotations = quat_from_matrix(poses[..., :3, :3])
        cosine = (rotations * reference[:, None, None]).sum(-1).abs().clamp(max=1)
        angles = 2 * torch.acos(cosine)
        difference = angles[..., 0] - angles[..., 1]
        tolerance_rad = 1.0e-5
        remaining |= both & (difference > tolerance_rad)
        if tie_break_cost is not None:
            compare = both & (difference.abs() <= tolerance_rad)
            evaluate = tie_break_cost
    if evaluate is not None:
        columns = compare.any(0)
        if columns.any():
            cost = (
                screened[:, columns]
                if screened is not None
                else _label_motion_cost(poses[:, columns], evaluate)
            )
            remaining[:, columns] |= compare[:, columns] & (cost[..., 1] < cost[..., 0])
    return mirrored.long()


@dataclass(frozen=True, slots=True, eq=False)
class RankedGraspSample(AffordanceSample):
    """One selected TCP per row with the exact command tested at that TCP."""

    candidate_ids: torch.Tensor
    close_qpos: torch.Tensor | None
    open_length: torch.Tensor | None
    target_gap: torch.Tensor | None
    alternate_ids: torch.Tensor | None = None
    alternate_poses: torch.Tensor | None = None
    pool: RankedGrasps | None = None


def sampled_close_qpos(sample: AffordanceSample | None) -> torch.Tensor | None:
    """Return the tested hand target when the provider supplied one."""
    return sample.close_qpos if isinstance(sample, RankedGraspSample) else None


def grasp_close_qpos(
    sample: AffordanceSample | None, configured: torch.Tensor
) -> torch.Tensor:
    """Resolve hand commands in endpoint order, leaving inactive rows unchanged."""
    selected = sampled_close_qpos(sample)
    if selected is None:
        return configured
    if selected.shape != configured.shape:
        raise ValueError("Validated grasp command does not match the bound hand.")
    return torch.where(sample.success[:, None], selected.to(configured), configured)


def _selected_grasp(
    sample: AffordanceSample,
    poses: torch.Tensor,
    ids: torch.Tensor,
    pool: RankedGrasps | None,
    *,
    alternate_ids: torch.Tensor | None = None,
    alternate_poses: torch.Tensor | None = None,
) -> RankedGraspSample:
    """Gather a complete command on device, with neutral padding for failed rows."""

    def gather(values: torch.Tensor | None) -> torch.Tensor | None:
        if values is None:
            return None
        if not len(values):
            return values.new_zeros((len(ids), *values.shape[1:]))
        result = values.index_select(0, ids.clamp_min(0))
        return result.masked_fill(
            (ids < 0)[:, None] if result.ndim == 2 else ids < 0, 0
        )

    return RankedGraspSample(
        success=sample.success,
        poses=poses,
        metadata=sample.metadata,
        candidate_ids=ids,
        close_qpos=gather(pool.close_qpos) if pool is not None else None,
        open_length=gather(pool.open_length) if pool is not None else None,
        target_gap=gather(pool.target_gap) if pool is not None else None,
        alternate_ids=alternate_ids,
        alternate_poses=alternate_poses,
        pool=pool if alternate_ids is not None else None,
    )


def _record_grasp_targets(sample: RankedGraspSample, pool: RankedGrasps | None) -> None:
    """Copy only the final selection into JSON diagnostics after command checks."""
    ids = sample.candidate_ids.tolist()
    metadata = sample.metadata
    metadata["candidate_ids"] = ids
    if pool is None:
        return

    def valid_rows(values: torch.Tensor) -> list:
        return [
            value if i >= 0 else None
            for i, value in zip(ids, values.tolist(), strict=True)
        ]

    # The pool index includes offsets from other command groups. Preserve the
    # original file identity and local index for per-label inspection/replay.
    rows = sample.candidate_ids.clamp_min(0)
    if len(pool.poses):
        metadata["label_ids"] = valid_rows(pool.label_ids[rows])
        metadata["label_keys"] = [
            pool.keys[key] if key is not None else None
            for key in valid_rows(pool.key_indices[rows])
        ]
    else:
        metadata["label_ids"] = [None] * len(ids)
        metadata["label_keys"] = [None] * len(ids)
    metadata["open_length"] = valid_rows(sample.open_length)
    metadata["close_qpos"] = valid_rows(sample.close_qpos)
    if sample.target_gap is not None:
        metadata["target_gap"] = valid_rows(sample.target_gap)


def validated_alternate_rows(sample: AffordanceSample) -> torch.Tensor:
    """Return rows whose selected group still has another tested, reachable side."""
    if isinstance(sample, RankedGraspSample) and sample.alternate_ids is not None:
        return sample.success & (sample.alternate_ids >= 0)
    return torch.zeros_like(sample.success)


def alternate_grasp_sample(
    sample: AffordanceSample, rows: torch.Tensor
) -> AffordanceSample | None:
    """Substitute the other exact label on requested rows that can retry."""
    if not isinstance(sample, RankedGraspSample) or sample.alternate_ids is None:
        return None
    assert sample.alternate_poses is not None
    changed = rows & validated_alternate_rows(sample)
    if not changed.any():
        return None
    poses = torch.where(changed[:, None, None], sample.alternate_poses, sample.poses)
    ids = torch.where(changed, sample.alternate_ids, sample.candidate_ids)
    result = _selected_grasp(sample, poses, ids, sample.pool)
    _record_grasp_targets(result, sample.pool)
    metadata = result.metadata
    sides = sample.alternate_ids.new_tensor(metadata["candidate_sides"])
    metadata.update(
        candidate_sides=torch.where(changed, 1 - sides, sides).tolist(),
        selected_poses=poses.detach().cpu().tolist(),
    )
    if matched := metadata.get("matched_preferred_local_pose"):
        metadata["matched_preferred_local_pose"] = [
            match and not flipped
            for match, flipped in zip(matched, changed.tolist(), strict=True)
        ]
    return result


def merge_grasp_motion(
    primary: dict[str, torch.Tensor],
    retried: dict[str, torch.Tensor],
    restored: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Keep each row's successful trajectory and synchronize matching phase boundaries."""
    from .primitives._helpers import pad_trajectory_to_length

    if tuple(primary) != tuple(retried):
        raise ValueError("Grasp alternatives must have the same motion phases.")
    merged = {}
    for name, first in primary.items():
        second = retried[name]
        if (first.shape[1] == 0) != (second.shape[1] == 0):
            raise ValueError(
                f"Cannot merge an empty and a nonempty grasp phase {name!r}."
            )
        length = max(first.shape[1], second.shape[1])
        if length:
            first = pad_trajectory_to_length(first, length)
            second = pad_trajectory_to_length(second, length)
        merged[name] = torch.where(restored[:, None, None], second, first)
    return merged


_Motion = TypeVar("_Motion")


def _retry_grasp_motion(
    sample: AffordanceSample,
    plan_motion: Callable[[AffordanceSample], tuple[torch.Tensor, _Motion]],
    merge: Callable[[_Motion, _Motion, torch.Tensor], _Motion],
    active: torch.Tensor | None,
) -> tuple[AffordanceSample, torch.Tensor, _Motion]:
    """Retry the failed rows on the certified sibling using the complete native planner."""
    success, phases = plan_motion(sample)
    success = success.reshape_as(sample.success) & sample.success
    if not isinstance(sample, RankedGraspSample) or sample.alternate_ids is None:
        return sample, success, phases
    failed = ~success & validated_alternate_rows(sample)
    if active is not None:
        failed &= active
    alternative = alternate_grasp_sample(sample, failed)
    if alternative is None:
        return sample, success, phases
    retry_success, retry_phases = plan_motion(alternative)
    restored = failed & retry_success.reshape_as(failed)
    adopted = alternate_grasp_sample(sample, restored)
    if adopted is None:
        return sample, success, phases
    return (
        adopted,
        success | restored,
        merge(phases, retry_phases, restored),
    )


def plan_grasp_motion(
    sample: AffordanceSample,
    plan_motion: Callable[
        [AffordanceSample], tuple[torch.Tensor, dict[str, torch.Tensor]]
    ],
    *,
    active: torch.Tensor | None = None,
) -> tuple[AffordanceSample, torch.Tensor, dict[str, torch.Tensor]]:
    """Retain successful rows and align their native phases when retrying a sibling."""
    return _retry_grasp_motion(sample, plan_motion, merge_grasp_motion, active)


def merge_grasp_trajectories(
    primary: tuple[torch.Tensor, dict[str, int]],
    retried: tuple[torch.Tensor, dict[str, int]],
    restored: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Merge assembled trajectories at their declared phase boundaries."""

    def split(full: torch.Tensor, lengths: dict[str, int]) -> dict[str, torch.Tensor]:
        return dict(
            zip(lengths, full.split(tuple(lengths.values()), dim=1), strict=True)
        )

    motions = merge_grasp_motion(split(*primary), split(*retried), restored)
    return (
        torch.cat(tuple(motions.values()), dim=1),
        {name: values.shape[1] for name, values in motions.items()},
    )


def plan_grasp_trajectory(
    sample: AffordanceSample,
    plan_trajectory: Callable[
        [AffordanceSample], tuple[torch.Tensor, torch.Tensor, dict[str, int]]
    ],
    *,
    active: torch.Tensor | None = None,
) -> tuple[AffordanceSample, torch.Tensor, torch.Tensor, dict[str, int]]:
    """Plan an assembled joint trajectory; merge phases only on a successful retry."""

    def plan(
        selected: AffordanceSample,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, dict[str, int]]]:
        success, full, lengths = plan_trajectory(selected)
        return success, (full, lengths)

    sample, success, (full, lengths) = _retry_grasp_motion(
        sample, plan, merge_grasp_trajectories, active
    )
    return sample, success, full, lengths


def select_ranked_grasp(
    labels: RankedGrasps | tuple[torch.Tensor, torch.Tensor, str],
    object_pose: torch.Tensor,
    env_ids: torch.Tensor,
    key: str,
    feasible: Callable[[torch.Tensor], torch.Tensor],
    *,
    sampling: AffordanceSamplingContext | None = None,
    approach_direction: torch.Tensor | None = None,
    tcp_tolerance_deg: float | None = None,
    check_selection: Callable[[RankedGraspSample], torch.Tensor] | None = None,
    motion_cost: Callable[[torch.Tensor], torch.Tensor] | None = None,
    motion_candidates: int = 32,
    reference_pose: Callable[[], torch.Tensor] | None = None,
    tie_break_cost: Callable[[torch.Tensor], torch.Tensor] | None = None,
    side_motion_cost: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> AffordanceSample:
    """Select a grasp group and a reachable, physically tested TCP within it.

    ``order[B,N]`` contains independent labels. In ``order[B,N,2]``, each
    ranked group gives the original and half-turn label IDs, with -1 for a
    missing side. Each group counts as one affordance branch. ``reference_pose``
    supplies the current world TCP. By default, groups with a reachable side
    within 90 degrees of local-Z twist come first in provider order. A group
    with only a farther reachable side remains a fallback. Within an angular
    tie, optional ``tie_break_cost`` compares joint travel. An explicit
    ``side_motion_cost`` chooses between reachable
    sides directly by travel while preserving the group's cache rank. A
    remaining tie preserves the original side.

    For external label providers, ``approach_direction`` first filters the whole
    pool by final TCP +Z in the live object pose, preserving provider order.

    ``motion_cost`` overrides the angular preference and ranks the first
    ``motion_candidates`` reachable groups against one another by joint travel.
    Further groups retained for sampling or collision fallback follow in cache
    order. Collision rejection tries the other reachable label in the same
    group before eliminating it. Groups beyond the motion shortlist use
    ``side_motion_cost`` when supplied and the wrist angle otherwise.

    ``feasible`` may return ``(reachable, travel)`` instead of a mask, where
    ``travel`` is the joint travel that ``motion_cost``, ``tie_break_cost`` and
    ``side_motion_cost`` would give those TCPs, measured from the IK solutions of the
    screening itself. The travel is then reused and those callables are not called.
    """
    local, order, cache_key = labels
    paired = order.ndim == 3
    singleton_sides = None
    if order.ndim == 2:
        order = order.unsqueeze(-1)
    elif not paired or order.size(-1) != 2:
        raise ValueError("Grasp label order must have shape (B,N) or (B,N,2).")
    if approach_direction is not None:
        order = _filter_external_grasp_labels(
            local, order, object_pose, approach_direction, tcp_tolerance_deg
        )
    if paired and not (order >= 0).all(-1).any():
        # Old caches and one-sided trials contain one real TCP per group.
        # Screen it once even when original-only and mirrored-only rows mix.
        singleton_sides = order[..., 0] < 0
        order = order.amax(dim=-1, keepdim=True)
    limit = max(32, 4 * sampling.count) if sampling and sampling.enabled else 1
    if check_selection is not None:
        limit = max(limit, 32)
    if motion_cost is not None:
        limit = max(limit, motion_candidates)
    capacity = max(1, min(limit, order.shape[1]))
    reference = None
    reference_xy = None
    if (
        paired
        and order.numel()
        and reference_pose is not None
        and side_motion_cost is None
        and (motion_cost is None or capacity > motion_candidates)
    ):
        reference = reference_pose().to(object_pose)
        if motion_cost is None:
            reference_xy = (
                object_pose[:, :3, :3].transpose(-1, -2) @ reference[:, :3, :2]
            )
    ranks, ids, poses, screened = _reachable_label_groups(
        local,
        order,
        object_pose,
        capacity,
        feasible,
        reference_xy,
    )
    eligible = (ids >= 0).any(-1)
    costs = torch.arange(capacity, device=poses.device, dtype=poses.dtype).expand_as(
        ranks
    )
    travel = None
    compared = min(motion_candidates, capacity)
    if motion_cost is not None and eligible.any():
        travel = (
            screened[:, :compared]
            if screened is not None
            else _label_motion_cost(poses[:, :compared], motion_cost)
        )

    sides = _preferred_label_sides(
        ids, poses, reference, tie_break_cost, travel, side_motion_cost, screened
    )
    rows = torch.arange(len(object_pose), device=order.device)
    groups = torch.arange(capacity, device=order.device)
    # Keep the group representatives stable while other environments retry.
    # A rejected side changes only the commanded pose for that group.
    preferred = poses[rows[:, None], groups, sides]
    match_sides = None
    match_poses = None
    if poses.size(2) == 2 and sampling is not None and sampling.enabled:
        prior = dict(sampling.preferred_local_poses).get(key)
        if prior is not None:
            # Both sides have the same position. Compare their world rotations
            # against the prior independently in each object's current frame.
            target = object_pose @ poses.new_tensor(prior).reshape(4, 4)
            delta = poses[..., :3, :3] - target[:, None, None, :3, :3]
            difference = delta.square().sum((-1, -2)).masked_fill(ids < 0, torch.inf)
            match_sides = difference.argmin(-1)
            match_poses = poses[rows[:, None], groups, match_sides]
    if travel is not None:
        motion = torch.full_like(costs, torch.inf)
        motion[:, :compared] = (
            travel[:, :compared].gather(2, sides[:, :compared, None]).squeeze(-1)
        )
        shortlist = torch.zeros_like(eligible)
        shortlist[:, :compared] = True
        # Cache rank breaks equal travel and orders the groups beyond the shortlist.
        costs = motion_ranked_costs(costs, eligible, shortlist, motion)

    pool = labels if isinstance(labels, RankedGrasps) else None
    while True:
        sample, selected, matched = _sample_pose_candidates_with_ids(
            AffordancePoseCandidates(preferred, costs, eligible),
            sampling,
            env_ids=env_ids,
            key=key,
            reference_poses=object_pose,
            preferred_match_poses=match_poses,
        )
        requested_side = sides[rows, selected]
        if match_sides is not None:
            assert matched is not None
            requested_side = torch.where(
                matched, match_sides[rows, selected], requested_side
            )
        chosen_side = requested_side
        if poses.size(2) == 2:
            chosen_side = torch.where(
                ids[rows, selected, requested_side] >= 0,
                requested_side,
                1 - requested_side,
            )
        # A checker can cache the entire trajectory. Resolve the actual label
        # and closing command before it sees the pose, including sibling retries.
        result = torch.where(
            sample.success[:, None, None],
            poses[rows, selected, chosen_side],
            sample.poses,
        )
        chosen_ids = ids[rows, selected, chosen_side].masked_fill(~sample.success, -1)
        alternate_ids = alternate_poses = None
        if poses.size(2) == 2 and check_selection is None:
            # Never expose an unchecked sibling past a host command checker.
            other = 1 - chosen_side
            alternate_ids = ids[rows, selected, other].masked_fill(~sample.success, -1)
            alternate_poses = poses[rows, selected, other]
        sample = _selected_grasp(
            sample,
            result,
            chosen_ids,
            pool,
            alternate_ids=alternate_ids,
            alternate_poses=alternate_poses,
        )
        if check_selection is None or not sample.success.any():
            break
        rejected = sample.success & ~check_selection(sample)
        if not rejected.any():
            changed = chosen_side != requested_side
            if paired and (sample.success & changed).any():
                metadata = sample.metadata
                metadata["selected_poses"] = result.detach().cpu().tolist()
                if matched := metadata.get("matched_preferred_local_pose"):
                    metadata["matched_preferred_local_pose"] = [
                        was_matched and not flipped
                        for was_matched, flipped in zip(
                            matched, changed.tolist(), strict=True
                        )
                    ]
            break
        rejected_rows = rows[rejected]
        rejected_groups = selected[rejected]
        ids[rejected_rows, rejected_groups, chosen_side[rejected]] = -1
        eligible[rejected_rows, rejected_groups] = (
            ids[rejected_rows, rejected_groups] >= 0
        ).any(-1)
    _record_grasp_targets(sample, pool)
    sample.metadata.update(
        validated_cache=cache_key,
        candidate_ranks=ranks[rows, selected].masked_fill(~sample.success, -1).tolist(),
    )
    if paired:
        if singleton_sides is not None and singleton_sides.size(1):
            chosen_side = singleton_sides[
                rows, ranks[rows, selected].clamp_min(0)
            ].long()
        sample.metadata["candidate_sides"] = chosen_side.masked_fill(
            ~sample.success, -1
        ).tolist()
    return sample


def reachable_path(
    robot: Robot,
    control_part: str,
    start_qpos: torch.Tensor,
    env_ids: torch.Tensor | None,
    waypoints: Iterable[torch.Tensor],
    *,
    return_joints: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """Continue batch IK from approach to grasp and across skill-specific waypoints.

    With ``return_joints`` also return the joint solution ``(B, M, dof)`` at each
    waypoint (valid where the path is feasible).
    """
    seed = start_qpos[:, None, :]
    feasible = torch.ones_like(seed[..., 0], dtype=torch.bool)
    joints_per_waypoint = []
    for poses in waypoints:
        seed = seed.expand(-1, poses.shape[1], -1)
        ok, joints = robot.compute_batch_ik(
            pose=poses,
            name=control_part,
            joint_seed=seed,
            **({"env_ids": env_ids} if env_ids is not None else {}),
        )
        feasible = feasible & ok.reshape(poses.shape[:2]).bool()
        seed = torch.where(feasible[..., None], joints.reshape_as(seed), seed)
        joints_per_waypoint.append(seed)
    if return_joints:
        return feasible, joints_per_waypoint
    return feasible


def offset_pose(poses: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Translate a batch of candidate poses without changing their rotations."""
    result = poses.clone()
    result[..., :3, 3] += delta
    return result


def pre_grasp_pose(poses: torch.Tensor, distance: float) -> torch.Tensor:
    """Back off from each final TCP pose along its own +Z approach axis."""
    return offset_pose(poses, -distance * poses[..., :3, 2])


def sample_link_grasp(
    affordance: AntipodalAffordance,
    generator: GraspPoseGenerator,
    link_pose: torch.Tensor,
    direction: torch.Tensor,
    context: PlanningContext,
    key: str,
    feasible: Callable[[torch.Tensor], torch.Tensor],
    hand_commands: tuple[torch.Tensor, torch.Tensor],
    *,
    reference_pose: Callable[[], torch.Tensor],
    fixed_grasp: bool = False,
) -> AffordanceSample:
    """Select a handle grasp on the live link using its provider's eligible candidates."""
    labels = validated_label_provider(
        generator, hand_commands, group_variants=True, fixed_grasp=fixed_grasp
    )
    if labels is not None:
        pool = labels(
            affordance.mesh_vertices,
            affordance.mesh_triangles,
            affordance.validation_attrs,
            link_pose,
            direction,
            on_support=False,
        )
        return select_ranked_grasp(
            pool,
            link_pose,
            context.env_ids,
            key,
            feasible,
            sampling=context.affordance_sampling,
            approach_direction=external_label_direction(labels, direction),
            reference_pose=reference_pose,
        )
    candidates = affordance.get_grasp_candidates(generator, link_pose, direction)
    return affordance.sample_candidates(
        candidates,
        sampling=context.affordance_sampling,
        env_ids=context.env_ids,
        key=key,
        reference_poses=link_pose,
    )
