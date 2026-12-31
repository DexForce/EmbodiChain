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

"""Tensor interpolation of sampled gripper surfaces."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING

import torch

from embodichain.utils.math import pose_inv

if TYPE_CHECKING:
    from .raycast import TriangleRayMesh

__all__ = [
    "FingerPadGap",
    "solve_gripper_opening",
    "interpolate_hand_samples",
    "closing_ground_clearance",
    "full_object_opening_mask",
    "GraspApproach",
    "adaptive_grasp_approaches",
    "opposite_grasp_end",
]


def solve_gripper_opening(
    gaps: torch.Tensor,
    qpos: torch.Tensor,
    widths: torch.Tensor,
    preload_ratio: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invert an already calibrated open-to-contact stroke, one row per grasp.

    Args:
        gaps: Strictly descending full pad distances in metres, shape (S,).
            The calibration owner checks monotonicity once when building the table.
        qpos: Joint commands at the corresponding samples, shape (S, D).
        widths: Candidate full contact widths in metres, shape (B,).
        preload_ratio: Fraction of the physical open gap to subtract once.
            Zero requests the unloaded contact pose.

    Returns:
        Target joint positions (B, D), unloaded target gaps (B,) and a boolean
        validity mask (B,) on the input widths' device. Invalid rows are parked
        open. The caller must exclude them from physical qualification.
    """
    if (
        isinstance(preload_ratio, bool)
        or not isinstance(preload_ratio, Real)
        or not 0 <= preload_ratio <= 1
    ):
        raise ValueError("preload_ratio must be a finite fraction in [0, 1].")
    if (
        gaps.ndim != 1
        or len(gaps) < 2
        or qpos.ndim != 2
        or len(qpos) != len(gaps)
        or widths.ndim != 1
        or not widths.is_floating_point()
    ):
        raise ValueError(
            "Expected calibrated gaps (S,), qpos (S,D) and floating widths (B,)."
        )
    # Rounding adjacent calibration samples to the query dtype can erase the
    # interval used for interpolation, even for a parked-open row.
    query_dtype = widths.dtype
    dtype = torch.promote_types(
        torch.float32, torch.promote_types(gaps.dtype, query_dtype)
    )
    widths = widths.to(dtype=dtype)
    gaps, qpos = gaps.to(widths), qpos.to(widths)
    valid = torch.isfinite(widths) & (widths > 0) & (widths <= gaps[0])
    target = (widths - preload_ratio * gaps[0]).clamp_min(gaps[-1])
    valid &= (target < widths) if preload_ratio else (widths >= gaps[-1])
    target = torch.where(valid, target, gaps[0])
    high = torch.searchsorted(-gaps, -target).clamp(1, len(gaps) - 1)
    low = high - 1
    weight = (gaps[low] - target) / (gaps[low] - gaps[high])
    commands = torch.lerp(qpos[low], qpos[high], weight[:, None])
    return commands.to(query_dtype), target.to(query_dtype), valid


@dataclass(frozen=True)
class _FixedPadGap:
    """Link-local contact points, ordered from negative to positive opening X."""

    order: tuple[int, int]
    anchors: torch.Tensor

    def measure(self, poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project the same material points onto the current bisector's X axis."""
        ordered = poses[:, self.order]
        points = (ordered[..., :3, :3] @ self.anchors[..., None]).squeeze(-1)
        points = points + ordered[..., :3, 3]
        return points[:, 1, 0] - points[:, 0, 0], points


class FingerPadGap:
    """Track opposing collision surfaces in a calibrated parallel-jaw contact frame.

    Args:
        meshes: Two pad-link-local collision meshes, including all physical
            pieces of each pad. Their order stays fixed throughout the stroke.
        opened: Open contact-from-link transforms, shape (1, 2, 4, 4).
        hinged: Measure sloping faces in the rotating jaw bisector frame.

    The contact frame's X axis is the opening direction. A small, continuous
    patch near the contact origin disambiguates the pad from proximal geometry
    on the same link. The patch follows the pads even when their closure arc
    moves in depth. All distances are in metres.
    """

    def __init__(
        self,
        meshes: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        opened: torch.Tensor,
        *,
        hinged: bool = False,
    ) -> None:
        from .raycast import TriangleRayMesh

        if len(meshes) != 2 or opened.shape != (1, 2, 4, 4):
            raise ValueError("Two collision pads and their open poses are required.")
        self._pad_meshes = meshes
        self._meshes: tuple[TriangleRayMesh, ...] = tuple(
            TriangleRayMesh(vertices, triangles) for vertices, triangles in meshes
        )
        # Cast from outside each link towards its inner face. Independent ray
        # origins keep the gap signed even after the fingers cross.
        self._reach = max(float(v.norm(dim=-1).amax()) for v, _ in meshes) + 0.001
        # The nominal contact origin can sit just beyond an open fingertip.
        # Search a wider window with a smaller patch for tilted fingertips.
        self._hinged = hinged
        radius = 32 if hinged else 12
        size = 2 * radius + 1
        grid = self._grid = torch.arange(
            -radius, radius + 1, device=opened.device, dtype=opened.dtype
        ) * (0.0005 if hinged else 0.001)
        yz = torch.cartesian_prod(grid, grid)[None]
        distance = yz.square().sum(-1)
        candidates = []
        for order in ((0, 1), (1, 0)):
            x = self._surfaces(opened, yz, order)
            windows = x.reshape(size, size, 2).unfold(0, 5, 1).unfold(1, 5, 1)
            # Bound local slope of each face and reject holes, steps and edges.
            span = windows.amax((-1, -2)) - windows.amin((-1, -2))
            covered = torch.zeros((size, size), device=x.device, dtype=torch.bool)
            covered[2:-2, 2:-2] = (span <= 0.002).all(-1)
            valid = covered.flatten() & (x[..., 1] > x[..., 0])
            score = torch.where(valid, distance, torch.inf)
            index = score.argmin()
            candidates.append((float(score[0, index]), order, index, x))
        nearest, self._order, index, x = min(candidates, key=lambda item: item[0])
        if not math.isfinite(nearest) or candidates[0][0] == candidates[1][0]:
            raise ValueError(
                "No unambiguous pair of opposing collision surfaces near the contact frame."
            )
        self._anchors = self._local_points(opened, x, yz, index)[..., None]
        # Increase local resolution for sloping/curved faces. Each face's
        # initial variation was bounded independently in the coarser window.
        self._offsets = (
            torch.cartesian_prod(
                grid[radius - 2 : radius + 3], grid[radius - 2 : radius + 3]
            )
            * 0.5
        )

    def _local_points(
        self,
        poses: torch.Tensor,
        x: torch.Tensor,
        yz: torch.Tensor,
        index: torch.Tensor,
    ) -> torch.Tensor:
        """Map the selected pair of surface hits back to their own links."""
        centers = torch.cat(
            (x[:, index, :, None], yz[:, index, None].expand(-1, 2, -1)), dim=-1
        )
        inverse = pose_inv(poses[:, self._order])
        return (
            inverse[..., :3, :3] @ centers.unsqueeze(-1) + inverse[..., :3, 3:]
        ).squeeze(-1)

    def _hinge_contacts(self, neutral: torch.Tensor) -> _FixedPadGap | None:
        """Find a common flat patch once, near the hinge's neutral position."""
        from torch.nn.functional import max_pool2d, pad

        # Look along opposing X directions in the same 32 mm window used at
        # full aperture. The neutral pose exposes the inner faces even when
        # one open fingertip has rolled back onto its housing.
        yz = torch.cartesian_prod(self._grid, self._grid)[None]
        x = self._surfaces(neutral, yz, self._order)
        # Require both inner faces to cover a 4 mm square with at most 0.2 mm
        # depth variation each. This rejects edges, steps and narrow protrusions
        # regardless of how the importer has triangulated a face.
        depth = x.transpose(1, 2).reshape(2, len(self._grid), len(self._grid))
        span = max_pool2d(depth, 9, 1) + max_pool2d(-depth, 9, 1)
        valid = (span <= 0.0002).all(0)
        if not valid.any():
            return None
        covered = pad(valid, (4, 4, 4, 4)).flatten()
        score = torch.where(covered, yz.square().sum(-1), torch.inf)
        local = self._local_points(neutral, x, yz, score.argmin())
        return _FixedPadGap(self._order, local[0])

    def _surfaces(
        self, poses: torch.Tensor, yz: torch.Tensor, order: tuple[int, int]
    ) -> torch.Tensor:
        from .raycast import cast_rays

        hits = []
        for pad, sign in zip(order, (-1, 1), strict=True):
            origin = poses[:, pad, 0, 3:4] - sign * self._reach
            rays = torch.cat(
                (origin[..., None].expand(-1, yz.shape[1], -1), yz), dim=-1
            )
            directions = torch.zeros_like(rays)
            directions[..., 0] = sign
            distance, _ = cast_rays(
                rays, directions, [(self._meshes[pad], poses[:, pad])], self._reach * 2
            )
            hits.append(origin + sign * distance)
        return torch.stack(hits, dim=-1)

    def _fixed_pad_clearance(
        self, poses: torch.Tensor, fixed: int, points: torch.Tensor
    ) -> torch.Tensor:
        """Find the fixed pad's largest intrusion from contact to the proximal face."""
        side = self._order.index(fixed)
        sign = 1 if side else -1
        half = 0.5 * (points[:, 1, 0] - points[:, 0, 0]).clamp_min(0)

        # An X extremum on a triangle clipped to this YZ rectangle occurs
        # either at a rectangle corner or on a clipped triangle edge.
        corners = points.new_tensor([[-1, -1], [-1, 0], [1, -1], [1, 0]])
        # Fixed material points can move apart in depth as the finger pivots.
        yz = points[:, :, 1:].mean(1, keepdim=True) + half[:, None, None] * corners
        lower, upper = yz[:, :1], yz[:, -1:]
        hits = self._surfaces(poses, yz, self._order)[:, :, side]
        nearest = (sign * hits).amin(1)
        vertices, faces = self._pad_meshes[fixed]
        pose = poses[:, fixed]
        # Bound temporary storage for detailed meshes across the 129 poses.
        for chunk in faces.split(1024):
            triangles = vertices[chunk.long()].reshape(-1, 3)
            start = triangles @ pose[:, :3, :3].transpose(-1, -2) + pose[:, None, :3, 3]
            end = start.unflatten(1, (-1, 3)).roll(-1, 2).flatten(1, 2)
            delta = end - start
            # Parallel edges yield infinite slab bounds. A 0/0 means the
            # edge lies on the boundary, so the entire interval is eligible.
            a = (lower - start[..., 1:]) / delta[..., 1:]
            b = (upper - start[..., 1:]) / delta[..., 1:]
            enter = torch.minimum(a, b).nan_to_num(nan=0).amax(-1).clamp_min(0)
            leave = torch.maximum(a, b).nan_to_num(nan=1).amin(-1).clamp_max(1)
            fraction = torch.where(sign * delta[..., 0] >= 0, enter, leave)
            x = sign * (start[..., 0] + fraction * delta[..., 0])
            nearest = torch.minimum(
                nearest, x.masked_fill(enter > leave, torch.inf).amin(1)
            )
        return sign * (sign * points[:, side, 0] - nearest).clamp_min(0)

    def measure(self, poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Measure signed distances at a common YZ location on both inner faces.

        Args:
            poses: Contact-from-link transforms in original pad order, (B, 2, 4, 4).

        Returns:
            Signed gap (B,) and negative/positive X endpoints (B, 2, 3).
            Rows without stable opposing surface coverage return NaNs.
        """
        ordered = poses[:, self._order]
        centers = ordered[..., :3, :3] @ self._anchors + ordered[..., :3, 3:]
        yz = centers[:, :, 1:, 0].mean(1, keepdim=True)
        if self._hinged:
            # Track the more distal anchor along the approach direction.
            yz[..., 1] = centers[:, :, 2, 0].amax(1, keepdim=True)
        yz = yz + self._offsets
        x = self._surfaces(poses, yz, self._order)
        gaps = x[..., 1] - x[..., 0]
        # A low order statistic captures first contact while ignoring isolated
        # triangle-edge outliers. Require most rays to see the same pad region.
        values, ids = gaps.sort(dim=1)
        rows = torch.arange(len(poses), device=poses.device)
        # For inclined faces use the central ray. A minimum over a patch
        # would shift the grasp center as the jaw changes inclination.
        selected = torch.full_like(rows, 12) if self._hinged else ids[:, 2]
        stable = (values[:, 20] - values[:, 2]) <= (0.004 if self._hinged else 0.002)
        stable &= torch.isfinite(gaps[rows, selected])
        points = torch.cat(
            (x[rows, selected, :, None], yz[rows, selected, None].expand(-1, 2, -1)),
            dim=-1,
        )
        return (
            torch.where(stable, gaps[rows, selected], torch.nan),
            torch.where(stable[:, None, None], points, torch.nan),
        )


def closing_ground_clearance(
    body: torch.Tensor,
    pads: torch.Tensor,
    gaps: torch.Tensor,
    widths: torch.Tensor,
    poses: torch.Tensor,
    *,
    ground_height: float,
) -> torch.Tensor:
    """Reduce floor clearance over the discrete open-to-contact hand stroke.

    Args:
        body: Hand body surface samples ``(G, V, 3)`` in the contact frame.
        pads: Pad surface samples ``(G, 2, P, 3)`` in the same frame.
        gaps: Strictly descending sample gaps ``(G,)``.
        widths: Proposed contact gaps ``(K,)``; narrower stroke samples are
            excluded because physical object contact arrests further closure.
        poses: World contact-frame poses ``(K, 4, 4)``.
        ground_height: Explicit horizontal world plane in metres.

    Returns:
        Minimum signed heights ``(K,)``, including an interpolated contact
        endpoint. Invalid poses or widths receive negative infinity. This is
        discrete geometry qualification, not continuous collision detection or
        evidence of physical contact. Intermediates contain at most 32 poses.
    """
    if not math.isfinite(ground_height):
        raise ValueError("ground_height must be finite.")
    if poses.shape != (len(widths), 4, 4) or widths.ndim != 1:
        raise ValueError("Closing ground queries need aligned poses and widths.")
    body, pads, gaps = body.to(poses), pads.to(poses), gaps.to(poses)
    widths = widths.to(poses)
    result = widths.new_full(widths.shape, float("inf"))
    valid = torch.isfinite(poses).all(-1).all(-1) & torch.isfinite(widths)
    valid &= (widths >= gaps[-1]) & (widths <= gaps[0])
    for start in range(0, len(widths), 32):
        stop = min(start + 32, len(widths))
        selected = widths[start:stop]
        normal = poses[start:stop, 2, :3]
        height = poses[start:stop, 2, 3] - ground_height
        end_body, end_pads = interpolate_hand_samples(body, pads, gaps, selected)
        end_points = torch.cat((end_body, end_pads.flatten(1, 2)), dim=1)
        clearance = (end_points * normal[:, None]).sum(-1).amin(-1) + height
        for state in range(len(gaps)):
            points = torch.cat((body[state], pads[state].flatten(0, 1)), dim=0)
            minimum = (points @ normal.T).amin(0) + height
            clearance = torch.minimum(
                clearance,
                torch.where(gaps[state] >= selected, minimum, torch.inf),
            )
        result[start:stop] = clearance
    return torch.where(valid, result, -torch.inf)


def interpolate_hand_samples(
    body: torch.Tensor,
    pads: torch.Tensor,
    gaps: torch.Tensor,
    widths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interpolate closing samples at candidate pad gaps, clamping at endpoints.

    Args:
        body: Body samples of shape ``(G, V, 3)``.
        pads: Two pad surfaces of shape ``(G, 2, P, 3)``.
        gaps: Strictly descending sample gaps of shape ``(G,)``, with G >= 2.
        widths: Candidate pad gaps of shape ``(K,)``; owns output dtype/device.

    Returns:
        Interpolated body and pad samples, with leading candidate dimension K.
        Inputs are not modified. Numeric validity and monotonicity belong to the
        geometry-construction boundary, avoiding repeated device synchronization.
    """
    if body.ndim != 3 or pads.ndim != 4 or gaps.ndim != 1 or widths.ndim != 1:
        raise ValueError("Invalid sampled hand tensor dimensions.")
    if len(gaps) < 2 or body.shape[0] != len(gaps) or pads.shape[0] != len(gaps):
        raise ValueError("Hand surfaces must share at least two gap samples.")
    if body.shape[-1] != 3 or pads.shape[1] != 2 or pads.shape[-1] != 3:
        raise ValueError("Hand geometry requires XYZ samples and two pads.")
    gaps = gaps.to(widths)
    high = torch.searchsorted(-gaps.contiguous(), -widths).clamp(1, len(gaps) - 1)
    low = high - 1
    alpha = ((gaps[low] - widths) / (gaps[low] - gaps[high])).clamp(0, 1)
    body, pads = body.to(widths), pads.to(widths)
    return (
        torch.lerp(body[low], body[high], alpha[:, None, None]),
        torch.lerp(pads[low], pads[high], alpha[:, None, None, None]),
    )


def full_object_opening_mask(
    vertices: torch.Tensor,
    poses: torch.Tensor,
    object_pose: torch.Tensor,
    opening: float,
) -> torch.Tensor:
    """Require the full local mesh to fit between open pads for each proposal.

    Args:
        vertices: Object-local points, shape (V, 3).
        poses: Candidate world grasp poses, shape (K, 4, 4).
        object_pose: Current object-to-world pose, broadcastable over candidates.
        opening: Calibrated maximum pad opening, in metres.

    Returns:
        Candidate validity mask. The source two-millimetre pad reserve and
        ordered 64-pose chunks remain unchanged; no physical grip is inferred.
    """
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError("Opening clearance requires non-empty mesh vertices (N, 3).")
    if (
        poses.ndim != 3
        or poses.shape[1:] != (4, 4)
        or object_pose.shape not in ((4, 4), (1, 4, 4))
    ):
        raise ValueError(
            "Opening clearance needs candidate poses (K,4,4) and one object pose."
        )
    if not math.isfinite(opening) or opening <= 0:
        raise ValueError("Opening clearance needs a positive finite opening.")
    relative = pose_inv(object_pose) @ poses
    accepted = torch.isfinite(relative).all(-1).all(-1)
    # Leave clearance at both pads beyond the millimetre-scale contact envelope.
    half_gap = opening * 0.5 - 0.002
    for start in range(0, len(poses), 64):
        chunk = relative[start : start + 64]
        axes = chunk[:, :3, 0]
        centers = (chunk[:, :3, 3] * axes).sum(-1)
        projection = vertices.to(poses) @ axes.T - centers[None]
        accepted[start : start + len(chunk)] &= torch.isfinite(projection).all(0) & (
            projection.abs().amax(0) <= half_gap
        )
    return accepted


@dataclass(frozen=True, slots=True)
class GraspApproach:
    """Read-only numeric direction and optional object-axis region for one trial."""

    direction: torch.Tensor
    axis: torch.Tensor | None
    positive: torch.Tensor

    def __post_init__(self) -> None:
        if (
            self.direction.ndim != 2
            or self.direction.shape[1] != 3
            or not torch.isfinite(self.direction).all()
        ):
            raise ValueError("Grasp approach directions must be finite (B,3).")
        if self.axis is not None and (
            self.axis.shape != self.direction.shape
            or not torch.isfinite(self.axis).all()
        ):
            raise ValueError("Grasp approach axes must be finite (B,3).")
        if (
            self.positive.shape != self.direction.shape[:1]
            or self.positive.dtype != torch.bool
        ):
            raise ValueError("Grasp approach region signs must be boolean (B,).")
        for name in ("direction", "axis", "positive"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, value.detach().clone())


def adaptive_grasp_approaches(
    axis: torch.Tensor,
    pose: torch.Tensor,
    tcp: torch.Tensor,
    *,
    ends: bool,
    positive: torch.Tensor | None = None,
    purpose: str = "pour",
) -> tuple[GraspApproach, ...]:
    """Order declared geometric approach alternatives without robot-name inference.

    Args:
        axis: Observed unit object axis, shape (B, 3).
        pose: Observed object poses, shape (B, 4, 4).
        tcp: Observed TCP poses with the same batch.
        ends: Whether opposite object-axis end regions are allowed.
        positive: Optional exact per-row end-region selection.
        purpose: Declared manipulation intent selecting source order.

    Returns:
        Ordered vertical/diagonal approaches and optional axis regions. The
        source direction, region and tie order are unchanged.
    """
    if purpose not in {"ordinary", "pour", "handover_source", "handover_receive"}:
        raise ValueError(f"Unknown grasp purpose: {purpose!r}.")
    down = torch.zeros_like(axis)
    down[:, 2] = -1
    toward = pose[:, :3, 3] - tcp[:, :3, 3]
    toward[:, 2] = 0
    length = torch.linalg.vector_norm(toward, dim=-1, keepdim=True)
    diagonal = toward / length.clamp_min(1e-6) * math.sin(math.pi / 3)
    diagonal[:, 2] = -0.5
    diagonal = torch.where(length > 1e-6, diagonal, down)
    vertical = axis[:, 2:3].abs() >= math.sqrt(0.5)
    directions = (
        (down, diagonal)
        if purpose in {"ordinary", "pour", "handover_source"}
        else (
            torch.where(vertical, diagonal, down),
            torch.where(vertical, down, diagonal),
        )
    )
    nearest = ((tcp[:, :3, 3] - pose[:, :3, 3]) * axis).sum(-1) >= 0
    parts = (
        (positive,)
        if positive is not None
        else ((nearest, ~nearest) if ends else (nearest,))
    )
    if purpose == "handover_source":
        # Preserve the source-side end before trying a crossed handover layout.
        return tuple(
            GraspApproach(direction, axis if ends else None, part)
            for part in parts
            for direction in directions
        )
    return tuple(
        GraspApproach(direction, axis if ends else None, part)
        for direction in directions
        for part in parts
    )


def opposite_grasp_end(
    axis: torch.Tensor,
    pose: torch.Tensor,
    source: torch.Tensor,
    destination: torch.Tensor,
) -> torch.Tensor:
    """Choose the receiver end opposite the source's projected grasp.

    Args:
        axis: Observed unit object axes ``(B,3)``.
        pose: Object poses ``(B,4,4)``.
        source: Current source TCP poses in the same world frame.
        destination: Current receiver TCP poses in the same world frame.

    Returns:
        Positive-end mask. Source projections within 1e-5 of the center retain
        the receiver-nearest end, including the original exact-zero tie.
    """
    projection = ((source[:, :3, 3] - pose[:, :3, 3]) * axis).sum(-1)
    near_destination = ((destination[:, :3, 3] - pose[:, :3, 3]) * axis).sum(-1) >= 0
    return torch.where(projection.abs() > 1e-5, projection < 0, near_destination)
