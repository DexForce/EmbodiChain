# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Reproducible pose sampling within Affordance-owned geometry."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import math
from typing import Any

import torch

__all__ = [
    "AffordancePoseCandidates",
    "AffordanceSample",
    "AffordanceSamplingContext",
]


_POSITION_EQUIVALENCE_M = 1.0e-4
_ROTATION_EQUIVALENCE_FROBENIUS = 1.0e-3


@dataclass(frozen=True, slots=True)
class AffordanceSamplingContext:
    """Immutable identity for reproducible parallel Affordance sampling.

    Args:
        count: Number of logical branches in each sampling group.
        seed: Host-selected base seed.
        episode_id: Host-selected episode or batch identity.
        attempt_id: Explicit resampling attempt identity.
        branch_override: Optional logical branch selected independently of the
            physical environment row.
        preferred_local_poses: Previously accepted reference-relative poses by
            sampling key, stored as immutable row-major matrices. A match must
            be a distinct non-nominal candidate in the current valid set.
    """

    count: int = 1
    seed: int = 0
    episode_id: int = 0
    attempt_id: int = 0
    branch_override: int | None = None
    branch_overrides: tuple[int, ...] | None = None
    preferred_local_poses: tuple[tuple[str, tuple[float, ...]], ...] = ()

    check_grasp_approach: (
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
    ) = field(default=None, kw_only=True, repr=False, compare=False)
    """Optional projected-path check taking physical row IDs and full-joint waypoints."""

    def __post_init__(self) -> None:
        if type(self.count) is not int or self.count < 1:
            raise ValueError("count must be a positive integer.")
        for name in ("seed", "episode_id", "attempt_id"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.branch_override is not None and (
            type(self.branch_override) is not int
            or not 0 <= self.branch_override < self.count
        ):
            raise ValueError("branch_override must be within the sampling count")
        if self.branch_overrides is not None:
            if not self.branch_overrides:
                raise ValueError("branch_overrides must be non-empty")
            if any(
                type(branch) is not int or not 0 <= branch < self.count
                for branch in self.branch_overrides
            ):
                raise ValueError("branch_overrides must stay within the sampling count")
            if self.branch_override is not None:
                raise ValueError(
                    "branch_override and branch_overrides are mutually exclusive"
                )
        if self.preferred_local_poses:
            poses = {}
            for key, values in self.preferred_local_poses:
                pose = tuple(values)
                if (
                    not isinstance(key, str)
                    or not key
                    or key in poses
                    or len(pose) != 16
                    or not all(map(math.isfinite, pose))
                ):
                    raise ValueError(
                        "preferred_local_poses requires unique keys and finite 4x4 matrices"
                    )
                poses[key] = pose
            object.__setattr__(self, "preferred_local_poses", tuple(poses.items()))

    @property
    def enabled(self) -> bool:
        """Whether more than the nominal branch was requested."""
        return self.count > 1

    def generator(self, key: str, *, group: int = 0) -> torch.Generator:
        """Create a private CPU generator for a stable named stream.

        Args:
            key: Non-empty sampling operation identity.
            group: Non-negative logical branch-group identity.

        Returns:
            A generator independent of PyTorch's global random state.
        """
        if type(key) is not str or not key:
            raise ValueError("key must be a non-empty string.")
        if type(group) is not int or group < 0:
            raise ValueError("group must be a non-negative integer.")
        payload = repr((self.seed, self.episode_id, self.attempt_id, key, group))
        seed = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little")
        return torch.Generator(device="cpu").manual_seed(seed % (2**63))

    def branch_for(self, env_id: int, *, row_index: int | None = None) -> int:
        """Return the selected branch for one environment identity."""
        if type(env_id) is not int or env_id < 0:
            raise ValueError("env_id must be a non-negative integer")
        if self.branch_overrides is not None:
            if row_index is None or not 0 <= row_index < len(self.branch_overrides):
                raise ValueError("row_index is required for branch_overrides")
            return self.branch_overrides[row_index]
        return (
            self.branch_override
            if self.branch_override is not None
            else env_id % self.count
        )

    def sample_range(
        self,
        nominal: float | torch.Tensor,
        bounds: tuple[float, float] | None,
        *,
        env_ids: torch.Tensor,
        key: str,
    ) -> torch.Tensor:
        """Stratify a legal scalar interval while retaining nominal branches.

        Args:
            nominal: Scalar or one value per environment row.
            bounds: Inclusive lower and upper bounds, or ``None`` for no freedom.
            env_ids: Stable non-negative environment identities, shape ``(B,)``.
            key: Sampling operation identity.

        Returns:
            Sampled values with shape ``(B,)`` on the environment device.
        """
        _validate_env_ids(env_ids)
        values = torch.as_tensor(nominal, dtype=torch.float32, device=env_ids.device)
        if values.ndim == 0 or values.shape == (1,):
            values = values.reshape(1).expand(env_ids.numel()).clone()
        elif values.shape == env_ids.shape:
            values = values.clone()
        else:
            raise ValueError("nominal must be scalar or match env_ids.")
        if not torch.isfinite(values).all():
            raise ValueError("nominal must contain only finite values.")
        if bounds is None or not self.enabled:
            return values
        lower, upper = _validate_range(bounds, name=key)
        if ((values < lower) | (values > upper)).any():
            raise ValueError("nominal must lie inside the sampling bounds.")

        groups: dict[int, torch.Tensor] = {}
        for row, env_id in enumerate(env_ids.cpu().tolist()):
            branch = self.branch_for(env_id, row_index=row)
            group = (
                0
                if self.branch_override is not None or self.branch_overrides is not None
                else env_id // self.count
            )
            if branch == 0:
                continue
            if group not in groups:
                generator = self.generator(key, group=group)
                strata = torch.randperm(self.count - 1, generator=generator)
                jitter = torch.rand(self.count - 1, generator=generator)
                groups[group] = (strata + jitter) / (self.count - 1)
            values[row] = lower + (upper - lower) * float(groups[group][branch - 1])
        return values

    def metadata(self) -> dict[str, object]:
        """Return JSON-compatible sampling provenance."""
        return {
            "count": self.count,
            "seed": self.seed,
            "episode_id": self.episode_id,
            "attempt_id": self.attempt_id,
            "branch_override": self.branch_override,
            "branch_overrides": self.branch_overrides,
            **(
                {"preferred_local_poses": self.preferred_local_poses}
                if self.preferred_local_poses
                else {}
            ),
        }


@dataclass(frozen=True, slots=True)
class AffordancePoseCandidates:
    """Batched pose candidates with cost and explicit validity.

    Args:
        poses: World-frame homogeneous poses with shape ``(B, K, 4, 4)``.
        costs: Lower-is-better candidate costs with shape ``(B, K)``.
        valid: Real-candidate mask with shape ``(B, K)``.
    """

    poses: torch.Tensor
    costs: torch.Tensor
    valid: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.poses, torch.Tensor):
            raise TypeError("poses must be a torch.Tensor.")
        if self.poses.ndim != 4 or self.poses.shape[-2:] != (4, 4):
            raise ValueError("poses must have shape (B, K, 4, 4).")
        shape = self.poses.shape[:2]
        if not all(shape):
            raise ValueError(
                "candidate batch and candidate dimensions must be non-empty."
            )
        if not isinstance(self.costs, torch.Tensor) or self.costs.shape != shape:
            raise ValueError("costs must match candidate shape (B, K).")
        if not isinstance(self.valid, torch.Tensor) or self.valid.shape != shape:
            raise ValueError("valid must match candidate shape (B, K).")
        if self.valid.dtype != torch.bool:
            raise TypeError("valid must have dtype torch.bool.")
        if not self.poses.is_floating_point() or not self.costs.is_floating_point():
            raise TypeError("poses and costs must use floating-point dtypes.")
        if (
            self.costs.device != self.poses.device
            or self.valid.device != self.poses.device
        ):
            raise ValueError("candidate tensors must share a device.")
        object.__setattr__(self, "poses", self.poses.clone())
        object.__setattr__(self, "costs", self.costs.clone())
        object.__setattr__(self, "valid", self.valid.clone())

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[tuple[torch.Tensor, torch.Tensor]],
        *,
        device: torch.device | str,
    ) -> AffordancePoseCandidates:
        """Pad variable candidate rows without making padding selectable.

        Args:
            rows: Per-row ``(poses, costs)`` values; rows may be empty.
            device: Output device.

        Returns:
            A rectangular candidate batch with explicit validity.
        """
        if not rows:
            raise ValueError("rows must be non-empty.")
        width = max(1, max(int(poses.shape[0]) for poses, _ in rows))
        output_device = torch.device(device)
        poses = torch.eye(4, dtype=torch.float32, device=output_device).repeat(
            len(rows), width, 1, 1
        )
        costs = torch.full(
            (len(rows), width), torch.inf, dtype=torch.float32, device=output_device
        )
        valid = torch.zeros((len(rows), width), dtype=torch.bool, device=output_device)
        for row, (row_poses, row_costs) in enumerate(rows):
            if not isinstance(row_poses, torch.Tensor) or not isinstance(
                row_costs, torch.Tensor
            ):
                raise TypeError("candidate rows must contain tensors.")
            count = int(row_poses.shape[0])
            if row_poses.shape != (count, 4, 4) or row_costs.shape != (count,):
                raise ValueError(
                    "candidate rows require poses (K, 4, 4) and costs (K,)."
                )
            poses[row, :count] = row_poses.to(device=output_device, dtype=torch.float32)
            costs[row, :count] = row_costs.to(device=output_device, dtype=torch.float32)
            valid[row, :count] = torch.isfinite(costs[row, :count]) & torch.isfinite(
                poses[row, :count]
            ).all(dim=(-1, -2))
        poses[~valid] = torch.eye(4, dtype=poses.dtype, device=output_device)
        return cls(poses=poses, costs=costs, valid=valid)


@dataclass(frozen=True, slots=True)
class AffordanceSample:
    """Owned result of one batched Affordance sampling operation.

    Args:
        success: Per-row legal-sample mask with shape ``(B,)``.
        poses: Selected poses with shape ``(B, 4, 4)``.
        metadata: Sampling provenance and selection diagnostics. Affordance
            samplers record ``pose_frame="world"``, ``selected_poses``, optional
            world-frame ``reference_poses``, ``env_ids``, and geometric
            ``success`` as JSON-compatible values. Row lists follow the input
            batch order. Failed rows retain identity placeholder poses and
            must be interpreted with ``success``; this is not IK or execution
            success. Candidate IDs identify only each row's candidate pool.
    """

    success: torch.Tensor
    poses: torch.Tensor
    metadata: dict[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.success, torch.Tensor):
            raise TypeError("success must be a torch.Tensor.")
        if self.success.dtype != torch.bool or self.success.ndim != 1:
            raise TypeError("success must be a one-dimensional boolean tensor.")
        if self.success.numel() == 0:
            raise ValueError("success must be non-empty.")
        if not isinstance(self.poses, torch.Tensor):
            raise TypeError("poses must be a torch.Tensor.")
        if self.poses.shape != (self.success.numel(), 4, 4):
            raise ValueError("poses must have shape (B, 4, 4) matching success.")
        if not self.poses.is_floating_point():
            raise TypeError("poses must use a floating-point dtype.")
        if self.poses.device != self.success.device:
            raise ValueError("success and poses must share a device.")
        if not torch.isfinite(self.poses).all():
            raise ValueError("poses must contain only finite values.")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping.")
        object.__setattr__(self, "success", self.success.clone())
        object.__setattr__(self, "poses", self.poses.clone())
        object.__setattr__(self, "metadata", deepcopy(dict(self.metadata)))


def _sample_pose_candidates(
    candidates: AffordancePoseCandidates,
    sampling: AffordanceSamplingContext | None,
    *,
    env_ids: torch.Tensor,
    key: str,
    reference_poses: torch.Tensor | None = None,
    preferred_match_poses: torch.Tensor | None = None,
) -> AffordanceSample:
    """Select poses for consumers that do not need the original tensor indices."""
    sample, _, _ = _sample_pose_candidates_with_ids(
        candidates,
        sampling,
        env_ids=env_ids,
        key=key,
        reference_poses=reference_poses,
        preferred_match_poses=preferred_match_poses,
    )
    return sample


def _sample_pose_candidates_with_ids(
    candidates: AffordancePoseCandidates,
    sampling: AffordanceSamplingContext | None,
    *,
    env_ids: torch.Tensor,
    key: str,
    reference_poses: torch.Tensor | None = None,
    preferred_match_poses: torch.Tensor | None = None,
) -> tuple[AffordanceSample, torch.Tensor, torch.Tensor | None]:
    """Select quality-ranked, geometrically distinct candidates by branch.

    A grouped candidate can supply a second representative for matching a
    previously accepted pose. Branch ordering and diversity still use the
    ordinary representative. A successful match returns the matching pose.
    """
    _validate_env_ids(env_ids)
    if type(key) is not str or not key:
        raise ValueError("key must be a non-empty string.")
    if env_ids.shape != candidates.poses.shape[:1]:
        raise ValueError("env_ids must match the candidate batch.")
    if env_ids.device != candidates.poses.device:
        raise ValueError("env_ids and candidates must share a device.")
    if reference_poses is not None:
        if reference_poses.shape != (len(env_ids), 4, 4):
            raise ValueError("reference_poses must have shape (B, 4, 4).")
        if reference_poses.device != candidates.poses.device:
            raise ValueError("reference_poses and candidates must share a device.")

    eligible = (
        candidates.valid
        & torch.isfinite(candidates.costs)
        & torch.isfinite(candidates.poses).all(dim=(-1, -2))
    )
    masked_costs = candidates.costs.masked_fill(~eligible, torch.inf)
    selected = masked_costs.argmin(dim=1)
    success = eligible.any(dim=1)
    unique_counts: list[int] = []
    reused: list[bool] = []
    preferred = (
        dict(sampling.preferred_local_poses).get(key)
        if sampling is not None and reference_poses is not None
        else None
    )
    matched = [False] * len(env_ids) if preferred is not None else []

    for row, env_id in enumerate(env_ids.cpu().tolist()):
        indices = torch.argsort(masked_costs[row], stable=True)
        indices = indices[eligible[row, indices]]
        if not len(indices):
            unique_counts.append(0)
            reused.append(False)
            continue
        if sampling is None or not sampling.enabled:
            unique_counts.append(len(indices))
            reused.append(False)
            continue

        indices = indices[: max(32, 4 * sampling.count)]
        geometry = candidates.poses[row, indices].clone()
        if reference_poses is not None:
            geometry = torch.linalg.inv(reference_poses[row]) @ geometry
        position = geometry[:, :3, 3]
        rotation = geometry[:, :3, :3].flatten(1)
        scale = torch.linalg.vector_norm(position.amax(0) - position.amin(0)).clamp_min(
            0.01
        )
        generator = sampling.generator(
            key,
            group=(
                0
                if sampling.branch_override is not None
                or sampling.branch_overrides is not None
                else env_id // sampling.count
            ),
        )
        jitter = torch.rand(len(indices), generator=generator).to(
            candidates.poses.device
        )
        order = [0]
        available = torch.ones(
            len(indices), dtype=torch.bool, device=candidates.poses.device
        )
        nearest = torch.full((len(indices),), torch.inf, device=candidates.poses.device)
        while True:
            last = order[-1]
            position_distance = torch.linalg.vector_norm(
                position - position[last], dim=1
            )
            rotation_distance = torch.linalg.vector_norm(
                rotation - rotation[last], dim=1
            )
            available &= ~(
                (position_distance <= _POSITION_EQUIVALENCE_M)
                & (rotation_distance <= _ROTATION_EQUIVALENCE_FROBENIUS)
            )
            nearest = torch.minimum(
                nearest, position_distance / scale + rotation_distance
            )
            if not available.any():
                break
            priority = nearest * (0.75 + 0.25 * jitter)
            order.append(int(priority.masked_fill(~available, -torch.inf).argmax()))
        branch = sampling.branch_for(env_id, row_index=row)
        choice = order[branch % len(order)]
        if preferred is not None and 0 < branch < len(order):
            prior = position.new_tensor(preferred).reshape(4, 4)
            alternatives = order[1:]
            if preferred_match_poses is None:
                matches = geometry[alternatives]
            else:
                matches = preferred_match_poses[row, indices[alternatives]]
                if reference_poses is not None:
                    matches = torch.linalg.inv(reference_poses[row]) @ matches
            delta_p = torch.linalg.vector_norm(matches[:, :3, 3] - prior[:3, 3], dim=1)
            delta_r = torch.linalg.vector_norm(
                matches[:, :3, :3] - prior[:3, :3], dim=(-2, -1)
            )
            # The same equivalence tolerances distinguish candidates above.
            equivalent = (delta_p <= _POSITION_EQUIVALENCE_M) & (
                delta_r <= _ROTATION_EQUIVALENCE_FROBENIUS
            )
            if equivalent.any():
                error = (delta_p / scale + delta_r).masked_fill(~equivalent, torch.inf)
                choice = alternatives[int(error.argmin())]
                matched[row] = True
        selected[row] = indices[choice]
        unique_counts.append(len(order))
        reused.append(branch >= len(order))

    rows = torch.arange(len(env_ids), device=candidates.poses.device)
    output = candidates.poses[rows, selected].clone()
    mask = torch.tensor(matched, device=rows.device) if matched else None
    if preferred_match_poses is not None and any(matched):
        output[mask] = preferred_match_poses[rows[mask], selected[mask]]
    output[~success] = torch.eye(
        4, dtype=candidates.poses.dtype, device=candidates.poses.device
    )
    sample = AffordanceSample(
        success=success,
        poses=output,
        metadata={
            **_pose_sampling_metadata(output, success, env_ids, reference_poses),
            "key": key,
            "sampling": None if sampling is None else sampling.metadata(),
            "candidate_ids": torch.where(success, selected, -1).cpu().tolist(),
            "valid_candidate_counts": eligible.sum(1).cpu().tolist(),
            "unique_candidate_counts": unique_counts,
            "reused": reused,
            **(
                {"matched_preferred_local_pose": matched}
                if preferred is not None
                else {}
            ),
        },
    )
    return sample, selected, mask


def _pose_sampling_metadata(
    poses: torch.Tensor,
    success: torch.Tensor,
    env_ids: torch.Tensor,
    reference_poses: torch.Tensor | None,
) -> dict[str, object]:
    """Snapshot selected geometry and its comparison frame in world coordinates."""
    if poses.shape[:1] != success.shape or success.shape != env_ids.shape:
        raise ValueError("poses, success, and env_ids must have matching rows")
    if poses.device != success.device or success.device != env_ids.device:
        raise ValueError("poses, success, and env_ids must share a device")
    if reference_poses is not None and (
        reference_poses.shape != poses.shape or reference_poses.device != poses.device
    ):
        raise ValueError("reference_poses must match selected pose rows and device")
    return {
        "pose_frame": "world",
        "selected_poses": poses.detach().cpu().tolist(),
        "reference_poses": (
            None if reference_poses is None else reference_poses.detach().cpu().tolist()
        ),
        "success": success.cpu().tolist(),
        "env_ids": env_ids.cpu().tolist(),
    }


def _row_sample(value: Any, row: int, batch_size: int) -> Any:
    """Extract a single JSON-compatible row from nested sampling diagnostics."""
    if isinstance(value, dict):
        return {key: _row_sample(item, row, batch_size) for key, item in value.items()}
    if isinstance(value, torch.Tensor):
        selected = value[row] if value.ndim and len(value) == batch_size else value
        return selected.detach().cpu().tolist()
    if isinstance(value, (tuple, list)):
        if len(value) == batch_size:
            return _row_sample(value[row], 0, -1)
        return [_row_sample(item, row, batch_size) for item in value]
    return value


def _sample_geometry(value: Any, path: str = "") -> dict[str, torch.Tensor]:
    """Extract actual selected poses in their declared reference frames."""
    result = {}
    if not isinstance(value, dict):
        return result
    if "selected_poses" in value:
        pose = torch.as_tensor(value["selected_poses"], dtype=torch.float64)
        if pose.shape != (4, 4):
            raise ValueError(
                "row-local affordance metadata must contain a 4x4 selected pose"
            )
        reference = value.get("reference_poses")
        if reference is not None:
            pose = torch.linalg.inv(torch.as_tensor(reference, dtype=pose.dtype)) @ pose
        result[path or "pose"] = pose
    for name, child in value.items():
        if isinstance(child, dict):
            result.update(_sample_geometry(child, f"{path}/{name}"))
    return result


def _roll_poses(poses: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate local x/y axes while preserving contact positions and z axes."""
    if poses.ndim != 3 or poses.shape[-2:] != (4, 4):
        raise ValueError("poses must have shape (B, 4, 4).")
    if angles.shape != poses.shape[:1] or angles.device != poses.device:
        raise ValueError("angles must match the pose batch and device.")
    result = poses.clone()
    cosine = angles.cos()[:, None]
    sine = angles.sin()[:, None]
    x_axis = poses[:, :3, 0]
    y_axis = poses[:, :3, 1]
    result[:, :3, 0] = cosine * x_axis + sine * y_axis
    result[:, :3, 1] = -sine * x_axis + cosine * y_axis
    return result


def _validate_env_ids(env_ids: torch.Tensor) -> None:
    if not isinstance(env_ids, torch.Tensor):
        raise TypeError("env_ids must be a torch.Tensor.")
    if env_ids.dtype != torch.long or env_ids.ndim != 1 or env_ids.numel() == 0:
        raise ValueError("env_ids must be a non-empty int64 vector.")
    if (env_ids < 0).any() or torch.unique(env_ids).numel() != env_ids.numel():
        raise ValueError("env_ids must be non-negative and unique.")


def _validate_range(bounds: tuple[float, float], *, name: str) -> tuple[float, float]:
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError(f"{name} must contain lower and upper bounds.")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in bounds
    ):
        raise ValueError(f"{name} must contain finite real bounds.")
    lower, upper = map(float, bounds)
    if lower > upper:
        raise ValueError(f"{name} lower bound must not exceed upper bound.")
    return lower, upper
