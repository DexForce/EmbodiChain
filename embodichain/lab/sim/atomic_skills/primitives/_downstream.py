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

"""Batched downstream TCP screening for rigid grasps, without executing a skill."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from embodichain.utils.math import (
    axis_angle_from_quat,
    axis_angle_to_rotation_matrix,
    quat_from_matrix,
)

from .place import PlaceOptions, _lifted_place_pose

if TYPE_CHECKING:
    from .pick_up import DownstreamFeasibility

_Solve = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
_Clearance = Callable[[torch.Tensor], torch.Tensor]


def _clear_mask(query: _Clearance, poses: torch.Tensor) -> torch.Tensor:
    """Reject accidental broadcasting across environments or candidate axes."""
    mask = query(poses)
    if (
        not isinstance(mask, torch.Tensor)
        or mask.dtype != torch.bool
        or mask.device != poses.device
        or mask.shape != poses.shape[:-2]
    ):
        raise ValueError(
            "Clearance must return one boolean per pose on the input device."
        )
    return mask


def _screen_leg(
    solve: _Solve,
    start: torch.Tensor,
    end: torch.Tensor,
    seed: torch.Tensor,
    valid: torch.Tensor,
    intervals: int,
    limit: torch.Tensor | None,
    *,
    rotation_step: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Seed ordered samples from the preceding IK result for all B x K x V rows."""
    pose = start.clone()
    for i in range(1, intervals + 1):
        if i == intervals:
            pose = end
        else:
            pose[..., :3, 3] = start[..., :3, 3].lerp(end[..., :3, 3], i / intervals)
            if rotation_step is not None:
                pose[..., :3, :3] = rotation_step @ pose[..., :3, :3]
        success, joints = solve(pose, seed)
        valid = valid & success & torch.isfinite(joints).all(-1)
        if limit is not None:
            valid &= ((joints - seed).abs() <= limit).all(-1)
        # Failed solvers can return NaNs. Keep their rows masked and never
        # feed a failed result to the next batched solver invocation.
        seed = torch.where(valid[..., None], joints, seed)
    return valid, seed


def _release_clearance(
    query: _Clearance,
    relation: torch.Tensor,
    target: torch.Tensor,
    release: torch.Tensor,
    retract: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Query the open hand only after release, with the object stationary."""
    # Native Place retracts by translation. Convert that displacement alone
    # to the object frame and reuse the calibrated TCP at the release sample.
    offset = retract[..., :3, 3] - release[..., :3, 3]
    local = (target[:, None, None, :3, :3].mT @ offset.unsqueeze(-1)).squeeze(-1)
    clear = torch.ones_like(offset[..., 0], dtype=torch.bool)
    # Limit temporary storage for long paths without one mesh lookup per IK sample.
    for first in range(0, steps + 1, 16):
        t = torch.arange(
            first, min(first + 16, steps + 1), device=offset.device, dtype=offset.dtype
        )
        poses = (
            relation.unsqueeze(-3).expand(*relation.shape[:-2], len(t), 4, 4).clone()
        )
        poses[..., :3, 3] += local[..., None, :] * (t[:, None] / steps)
        clear &= _clear_mask(query, poses).all(-1)
    return clear


def screen_paths(
    solve: _Solve,
    config: DownstreamFeasibility,
    object_pose: torch.Tensor,
    object_to_tcp: torch.Tensor,
    lifted: torch.Tensor,
    lift_qpos: torch.Tensor,
    eligible: torch.Tensor,
    targets: tuple[torch.Tensor, ...],
    place: PlaceOptions | None,
    velocity_limits: torch.Tensor | None,
    clearance: _Clearance | None,
) -> torch.Tensor:
    """Screen ordered carry targets and, only for a declared Place, release/exit.

    The world-frame rotation increment is shared by all grasps of an object.
    Compute it once per environment and leg. Stream samples in temporal order
    and chunk only the candidate axis, preserving physical environment IDs.
    """
    limit = None
    if config.max_joint_step:
        if len(config.max_joint_step) != lift_qpos.shape[-1]:
            raise ValueError(
                "max_joint_step must have one entry per control-part joint."
            )
        limit = lift_qpos.new_tensor(config.max_joint_step)
    steps = config.path_samples
    if velocity_limits is not None and config.segment_duration is not None:
        velocity_step = velocity_limits[:, None, None, :] * (
            config.segment_duration / steps
        )
        limit = velocity_step if limit is None else torch.minimum(limit, velocity_step)

    previous = object_pose
    legs = []
    for target in targets:
        # Quarantine a missing scene observation before rotation conversion
        # and IK. A fallback pose must never turn that row into a success.
        finite = torch.isfinite(target).all((-1, -2))
        eligible = eligible & finite[:, None, None]
        target = torch.where(finite[:, None, None], target, previous)
        delta = target[..., :3, :3] @ previous[..., :3, :3].transpose(-1, -2)
        angle = axis_angle_from_quat(quat_from_matrix(delta))
        legs.append(
            (target, axis_angle_to_rotation_matrix(angle / steps)[:, None, None])
        )
        previous = target

    result = torch.empty_like(eligible)
    for first in range(0, eligible.shape[1], config.candidate_batch_size):
        batch = slice(first, first + config.candidate_batch_size)
        relation = object_to_tcp[:, batch]
        start = lifted[:, batch]
        seed = lift_qpos[:, batch]
        valid = eligible[:, batch] & torch.isfinite(seed).all(-1)
        seed = torch.where(valid[..., None], seed, 0.0)
        for index, (target, rotation) in enumerate(legs):
            destination = target[:, None, None] @ relation
            placing = place is not None and index == len(targets) - 1
            end = (
                _lifted_place_pose(
                    destination, place, height=place.approach_lift_height
                )
                if placing
                else destination
            )
            valid, seed = _screen_leg(
                solve, start, end, seed, valid, steps, limit, rotation_step=rotation
            )
            start = end
        if place is not None:
            valid, seed = _screen_leg(
                solve, start, destination, seed, valid, steps, limit
            )
            if config.check_retreat:
                retract = _lifted_place_pose(destination, place)
                valid, _ = _screen_leg(
                    solve, destination, retract, seed, valid, steps, limit
                )
                if clearance is not None:
                    valid &= _release_clearance(
                        clearance, relation, target, destination, retract, steps
                    )
            elif clearance is not None:
                valid &= _clear_mask(clearance, relation)
        result[:, batch] = valid
    return result
