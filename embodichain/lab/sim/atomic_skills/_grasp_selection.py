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

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from embodichain.lab.sim.affordance.grasp.cache import (
    ValidatedGraspCache,
    validated_label_provider,
)

from embodichain.lab.sim.affordance.sampling import (
    AffordancePoseCandidates,
    AffordanceSample,
    AffordanceSamplingContext,
    _sample_pose_candidates,
)

if TYPE_CHECKING:
    from embodichain.lab.sim.objects import Robot
    from embodichain.toolkits.graspkit.pg_grasp import GraspPoseGenerator
    from embodichain.lab.sim.affordance.interactions import AntipodalAffordance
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


def prepare_grasp_request(
    request: ResolvedSkillRequest,
    generators: Mapping[str, GraspPoseGenerator],
    context: PlanningContext,
    *,
    output_dir: Path | None = None,
    require_all_hands: bool = False,
    handover_from_held: bool = False,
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

    Returns:
        Cache paths per hand, one for each distinct effective open/grasp pair.
        Skills and goals that bypass sampled physical labels return an empty mapping.
    """
    from embodichain.lab.sim.affordance import AntipodalAffordance

    if request.skill_id not in SAMPLED_GRASP_SKILLS:
        return {}
    goal, options = request.goal, request.skill_options
    affordance = getattr(getattr(goal, "semantics", None), "affordance", None)
    if (
        not isinstance(affordance, AntipodalAffordance)
        or getattr(goal, "grasp_xpos", None) is not None
    ):
        return {}
    endpoints = request.binding.endpoints
    adjustment = None
    if request.skill_id == "pick_up":
        if options.fixed_object_to_eef is not None:
            return {}
        adjustment = pickup_adjustment(options)
    elif request.skill_id == "hand_over":
        adjustment = handover_adjustment(options.grasp_retract_distance)
        if handover_from_held:
            endpoints = (request.binding.endpoint("destination", "grasp"),)
    elif (
        request.skill_id == "coordinated_pickment"
        and options.paired_object_to_eef is not None
    ):
        return {}

    dtype = (
        torch.float32
        if request.skill_id in {"hand_over", "coordinated_pickment"}
        else context.robot.qpos.dtype
    )
    paths = {}
    for endpoint in endpoints:
        if endpoint.endpoint_id != "grasp":
            continue
        part = endpoint.target.target_id
        if require_all_hands and part not in generators:
            raise KeyError(
                f"No grasp-pose generator is installed for endpoint target {part!r}."
            )
        cache = validated_label_provider(generators.get(part))
        if isinstance(cache, ValidatedGraspCache):
            commands = grasp_commands(
                endpoint,
                num_envs=context.batch_size,
                device=context.robot.qpos.device,
                dtype=dtype,
            )
            pairs = torch.stack(commands, dim=1).detach().cpu().unique(dim=0)
            paths[part] = tuple(
                cache.precompute(
                    affordance.mesh_vertices,
                    affordance.mesh_triangles,
                    affordance.validation_attrs,
                    hand_commands=(opened, closed),
                    pose_adjustment=adjustment,
                    output_dir=output_dir,
                )
                for opened, closed in pairs
            )
    return paths


_LABEL_CHUNK_SIZE = 50


def _reachable_label_groups(
    local: torch.Tensor,
    order: torch.Tensor,
    object_pose: torch.Tensor,
    capacity: int,
    feasible: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep the reachable sides of the first reachable groups in each row."""
    batch, group_count, side_count = order.shape
    ranks = order.new_full((batch, capacity), -1)
    ids = order.new_full((batch, capacity, side_count), -1)
    poses = torch.eye(4).to(object_pose).repeat(batch, capacity, side_count, 1, 1)
    if not len(local) or not group_count:
        return ranks, ids, poses
    counts = order.new_zeros(batch)
    # Rows may have different lengths, or a missing group before a valid one.
    group_indices = torch.arange(group_count, device=order.device)
    last = torch.where((order >= 0).any(-1), group_indices, -1).amax(1)
    # Keep the IK batch bounded in TCPs, including when both sides were tested.
    chunk = _LABEL_CHUNK_SIZE // side_count
    for offset in range(0, group_count, chunk):
        block = order[:, offset : offset + chunk]
        world = object_pose[:, None, None] @ local[block.clamp_min(0)]
        ok = (block >= 0) & feasible(world.flatten(1, 2)).reshape_as(block)
        reachable = ok.any(-1)
        slots = counts[:, None] + reachable.long().cumsum(1) - 1
        rows, cols = torch.where(reachable & (slots < capacity))
        dest = slots[rows, cols]
        ranks[rows, dest] = offset + cols
        ids[rows, dest] = block[rows, cols].masked_fill(~ok[rows, cols], -1)
        poses[rows, dest] = world[rows, cols]
        counts += reachable.sum(1)
        if ((counts >= capacity) | (last < offset + chunk)).all():
            break
    return ranks, ids, poses


def _label_motion_cost(
    poses: torch.Tensor, evaluate: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """Evaluate joint travel with at most one IK block of TCPs per call."""
    blocks = poses.flatten(1, 2).split(_LABEL_CHUNK_SIZE, dim=1)
    cost = torch.cat([evaluate(block) for block in blocks], dim=1).to(poses)
    cost = cost.reshape(poses.shape[:3])
    return cost.masked_fill(~torch.isfinite(cost), torch.inf)


def _preferred_label_sides(
    ids: torch.Tensor,
    poses: torch.Tensor,
    reference_pose: Callable[[], torch.Tensor] | None,
    tie_break_cost: Callable[[torch.Tensor], torch.Tensor] | None,
    travel: torch.Tensor | None,
) -> torch.Tensor:
    """Compare certified sides within each group, independently of other groups."""
    sides = torch.zeros_like(ids[..., 0])
    if ids.shape[-1] == 1:
        return sides
    both = (ids >= 0).all(-1)
    mirrored = ids[..., 0] < 0
    if travel is not None:
        prefix = travel.shape[1]
        mirrored[:, :prefix] |= both[:, :prefix] & (travel[..., 1] < travel[..., 0])
        # Later groups follow geometric order and use only the wrist angle.
        both = both[:, prefix:]
        poses = poses[:, prefix:]
        angular_sides = mirrored[:, prefix:]
        tie_break_cost = None
    else:
        angular_sides = mirrored
    if reference_pose is not None and both.any():
        # abs(q . q_ref) gives the same angle for either quaternion sign, and
        # remains well conditioned when both rotations are near a half-turn.
        from embodichain.utils.math import quat_from_matrix

        reference = quat_from_matrix(reference_pose().to(poses)[:, :3, :3])
        rotations = quat_from_matrix(poses[..., :3, :3])
        cosine = (rotations * reference[:, None, None]).sum(-1).abs().clamp(max=1)
        angles = 2 * torch.acos(cosine)
        difference = angles[..., 0] - angles[..., 1]
        tolerance_rad = 1.0e-5
        angular_sides |= both & (difference > tolerance_rad)
        if tie_break_cost is not None:
            ties = both & (difference.abs() <= tolerance_rad)
            columns = ties.any(0)
            if columns.any():
                cost = _label_motion_cost(poses[:, columns], tie_break_cost)
                angular_sides[:, columns] |= ties[:, columns] & (
                    cost[..., 1] < cost[..., 0]
                )
    return mirrored.long()


def select_ranked_grasp(
    labels: tuple[torch.Tensor, torch.Tensor, str],
    object_pose: torch.Tensor,
    env_ids: torch.Tensor,
    key: str,
    feasible: Callable[[torch.Tensor], torch.Tensor],
    *,
    sampling: AffordanceSamplingContext | None = None,
    check_selection: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    motion_cost: Callable[[torch.Tensor], torch.Tensor] | None = None,
    motion_candidates: int = 32,
    reference_pose: Callable[[], torch.Tensor] | None = None,
    tie_break_cost: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> AffordanceSample:
    """Select a grasp group and a reachable, physically tested TCP within it.

    ``order[B,N]`` contains independent labels. In ``order[B,N,2]``, each
    ranked group gives the original and half-turn label IDs, with -1 for a
    missing side. Each group counts as one affordance branch. ``reference_pose``
    supplies the current world TCP for the rotation comparison when both sides
    are reachable. Within an angular tie, optional ``tie_break_cost`` compares
    joint travel. A remaining tie preserves the original side.

    ``motion_cost`` overrides the angular preference and ranks the first
    ``motion_candidates`` reachable groups against one another by joint travel.
    Further groups retained for sampling or collision fallback follow in cache
    order. Collision rejection tries the other reachable label in the same
    group before eliminating it. Groups beyond the motion shortlist use the
    wrist angle alone for their choice of side.
    """
    local, order, cache_key = labels
    paired = order.ndim == 3
    singleton_sides = None
    if order.ndim == 2:
        order = order.unsqueeze(-1)
    elif not paired or order.size(-1) != 2:
        raise ValueError("Grasp label order must have shape (B,N) or (B,N,2).")
    elif not (order >= 0).all(-1).any():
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
    ranks, ids, poses = _reachable_label_groups(
        local, order, object_pose, capacity, feasible
    )
    eligible = (ids >= 0).any(-1)
    costs = ranks.to(poses.dtype)
    travel = None
    compared = min(motion_candidates, capacity)
    if motion_cost is not None and eligible.any():
        travel = _label_motion_cost(poses[:, :compared], motion_cost)

    sides = _preferred_label_sides(ids, poses, reference_pose, tie_break_cost, travel)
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
        motion = travel[:, :compared].gather(2, sides[:, :compared, None]).squeeze(-1)
        # Preserve the cache-rank tie breaker of flat physical-label shortlists.
        motion = motion.nan_to_num(nan=1.0e6, posinf=1.0e6, neginf=1.0e6)
        costs = torch.where(eligible, 1.0e7 + costs, costs)
        costs[:, :compared] = motion + 1.0e-6 * ranks[:, :compared]

    while True:
        sample = _sample_pose_candidates(
            AffordancePoseCandidates(preferred, costs, eligible),
            sampling,
            env_ids=env_ids,
            key=key,
            reference_poses=object_pose,
            preferred_match_poses=match_poses,
        )
        selected = order.new_tensor(sample.metadata["candidate_ids"]).clamp_min(0)
        requested_side = sides[rows, selected]
        if match_sides is not None:
            matched = torch.tensor(
                sample.metadata["matched_preferred_local_pose"], device=rows.device
            )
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
        if check_selection is None or not sample.success.any():
            break
        # The command checker can cache the trajectory for the complete batch.
        # Always pass it the actual pose in every successful row.
        result = torch.where(
            sample.success[:, None, None],
            poses[rows, selected, chosen_side],
            sample.poses,
        )
        rejected = sample.success & ~check_selection(result, sample.success)
        if not rejected.any():
            changed = chosen_side != requested_side
            if paired and (sample.success & changed).any():
                metadata = dict(
                    sample.metadata, selected_poses=result.detach().cpu().tolist()
                )
                if matched := metadata.get("matched_preferred_local_pose"):
                    metadata["matched_preferred_local_pose"] = [
                        was_matched and not flipped
                        for was_matched, flipped in zip(
                            matched, changed.tolist(), strict=True
                        )
                    ]
                sample = AffordanceSample(sample.success, result, metadata)
            break
        rejected_rows = rows[rejected]
        rejected_groups = selected[rejected]
        ids[rejected_rows, rejected_groups, chosen_side[rejected]] = -1
        eligible[rejected_rows, rejected_groups] = (
            ids[rejected_rows, rejected_groups] >= 0
        ).any(-1)
    sample.metadata.update(
        validated_cache=cache_key,
        candidate_ids=ids[rows, selected, chosen_side]
        .masked_fill(~sample.success, -1)
        .tolist(),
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
) -> torch.Tensor:
    """Continue batch IK from approach to grasp and across skill-specific waypoints."""
    seed = start_qpos[:, None, :]
    feasible = torch.ones_like(seed[..., 0], dtype=torch.bool)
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
    return feasible


def offset_pose(poses: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Translate a batch of candidate poses without changing their rotations."""
    result = poses.clone()
    result[..., :3, 3] += delta
    return result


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
) -> AffordanceSample:
    """Check physical handle labels on the live link; custom query services own their sampling."""
    labels = validated_label_provider(generator, hand_commands, group_variants=True)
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
            reference_pose=reference_pose,
        )
    return affordance.sample_candidates(
        affordance.get_grasp_candidates(generator, link_pose, direction),
        sampling=context.affordance_sampling,
        env_ids=context.env_ids,
        key=key,
        reference_poses=link_pose,
    )
