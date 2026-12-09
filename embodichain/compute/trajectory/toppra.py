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

"""Pure tensor operations for differentiable joint-path time parameterization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from ._toppra_warp import _retime_toppra_warp, _tensor_limits, _tensor_path_lengths

__all__ = [
    "retime_joint_paths",
    "retime_joint_paths_at_arrivals",
    "retime_synchronized_joint_paths",
]

_Limits = float | Sequence[float] | torch.Tensor
_RetimedPath = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]
_ArrivalPath = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def retime_joint_paths(
    positions: torch.Tensor,
    velocity_limits: float | Sequence[float] | torch.Tensor,
    acceleration_limits: float | Sequence[float] | torch.Tensor,
    *,
    path_lengths: torch.Tensor | None = None,
    sample_count: int | None = None,
    sample_dt: float | None = None,
    grid_size: int = 100,
    output_dtype: torch.dtype | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Fit and time joint paths with CPU/CUDA Warp TOPPRA.

    Args:
        positions: Joint paths ``(B >= 1, N >= 2, J >= 1)``, float32 or float64.
        velocity_limits: Scalar, ``(J,)`` magnitudes or signed ``(J,2)`` bounds
            containing zero, shared by the batch. Robot caps are caller-owned.
        acceleration_limits: Acceleration bounds with the same supported forms.
        path_lengths: Integer input-prefix lengths ``(B,)``, each in ``[2,N]``.
            Padding is excluded; existing filtering applies inside the prefix.
            Repeated final nodes retain the solver's final-knot geometry.
        sample_count: Fixed output width. Defaults to ``N`` if neither sampling
            argument is supplied. Mutually exclusive with ``sample_dt``.
        sample_dt: Positive upper bound on seconds between samples. Each row is
            sampled uniformly over its solved duration; this is not a fixed
            controller clock. Shorter rows are padded to the batch maximum.
        grid_size: Minimum timing grid size, at least three. Actual work also
            depends on the input node count.
        output_dtype: Optional float32/float64 output precision. Defaults to the
            input precision. Float64 avoids position quantization when dense
            outputs are differentiated. Input filtering keeps input precision.

    Returns:
        Plain tensor tuple ``(q, qd, qdd, dt, success, lengths)``. The first
        three tensors are ``(B,M,J)``, ``dt`` is ``(B,M)``, and the final tensors
        are ``(B,)`` bool/int64. Failed rows are zero-filled with length zero;
        stationary successes retain two valid zero-time samples. Padding repeats
        endpoints with zero derivatives/intervals. Duration is ``dt.sum(-1)``.
        Solver success does not certify task completion or geometric validity.

    Raises:
        ValueError: For malformed shapes, precision, lengths, limits or sampling.

    Note:
        Positions and tensor limits retain first-order gradients. Filtering,
        grid/sampling topology and active constraints are held fixed during
        backward; gradients need not exist at their switches. Stationary
        durations and failed rows supply no timing gradient. Higher-order
        derivatives are unsupported. Internal computation is float64.
    """
    return _retime_paths(
        positions,
        velocity_limits,
        acceleration_limits,
        path_lengths=path_lengths,
        sample_count=sample_count,
        sample_dt=sample_dt,
        grid_size=grid_size,
        output_dtype=output_dtype,
        preserve_waypoints=False,
    )


def _retime_paths(
    positions: torch.Tensor,
    velocity_limits: _Limits,
    acceleration_limits: _Limits,
    *,
    path_lengths: torch.Tensor | None,
    sample_count: int | None,
    sample_dt: float | None,
    grid_size: int,
    output_dtype: torch.dtype | None,
    preserve_waypoints: bool,
) -> _RetimedPath:
    if not isinstance(positions, torch.Tensor) or positions.ndim != 3:
        raise ValueError("positions must be a (B, N, J) tensor")
    if sample_count is None and sample_dt is None:
        sample_count = positions.shape[1]
    values = _retime_toppra_warp(
        positions,
        velocity_limits,
        acceleration_limits,
        path_lengths=path_lengths,
        sample_count=sample_count,
        sample_dt=sample_dt,
        grid_size=grid_size,
        output_dtype=output_dtype,
        preserve_waypoints=preserve_waypoints,
    )
    lengths = (values["dt"] > 0).sum(-1).add(1).clamp_min(2)
    lengths = torch.where(values["success"], lengths, 0)
    # Quantity is a rectangular tensor contract even for all-static/failed
    # batches. Validity remains explicit in success and lengths.
    if sample_count is not None:
        extra = sample_count - values["positions"].shape[1]
        if extra:
            for key in ("positions", "velocities", "accelerations", "dt"):
                value = values[key]
                shape = (value.shape[0], extra, *value.shape[2:])
                padding = (
                    value[:, -1:].expand(shape)
                    if key == "positions"
                    else value.new_zeros(shape)
                )
                values[key] = torch.cat((value, padding), dim=1)
    return (
        values["positions"],
        values["velocities"],
        values["accelerations"],
        values["dt"],
        values["success"],
        lengths,
    )


def retime_joint_paths_at_arrivals(
    positions: torch.Tensor,
    velocity_limits: _Limits,
    acceleration_limits: _Limits,
    arrival_indices: torch.Tensor,
    *,
    sample_dt: float,
    path_lengths: torch.Tensor | None = None,
    grid_size: int = 100,
    output_dtype: torch.dtype | None = None,
) -> _ArrivalPath:
    """Retime explicit ordered visits as rest boundaries without dropping geometry.

    Each phase between declared visits is solved once by the shared TOPPRA
    backend. Source knots within a phase retain PCHIP geometry and are sampled
    explicitly; they do not become additional rest boundaries. The declared
    visits have zero velocity. Acceleration is the solver's one-sided value
    from the incoming phase and may jump when the next phase begins.

    Args:
        positions: Joint paths ``(B,N,J)`` in radians, float32 or float64.
        velocity_limits: Scalar, ``(J,)`` or signed ``(J,2)`` bounds in rad/s.
        acceleration_limits: Bounds with the same forms, in rad/s².
        arrival_indices: Integer ``(B,K)`` source indices on the path device.
            Each row is a strictly increasing valid prefix followed by -1.
            Index zero may identify an initial visit; repeated configurations
            at distinct indices remain distinct events.
        sample_dt: Positive upper bound on solved sample spacing in seconds.
            A stationary phase ending in a distinct visit receives one interval
            of this duration. This is not an exact controller period.
        path_lengths: Optional valid input-prefix counts, each in ``[2,N]``.
        grid_size: Minimum timing grid size, at least three.
        output_dtype: Optional float32/float64 output precision.

    Returns:
        ``(q, qd, qdd, dt, success, lengths, arrivals)``. The first six tensors
        follow :func:`retime_joint_paths`; ``arrivals`` is ``(B,K)`` with source
        event identities mapped to output indices. A failed phase fails its
        entire row: quantities become zero, length zero and arrivals -1.
        Successful padding holds the terminal position with zero derivatives
        and intervals. Results preserve first-order gradients under the base
        solver's fixed-topology assumptions; event indices are discrete.

    Raises:
        ValueError: Invalid paths, timing, bounds, lengths or arrival ordering.
    """
    from ._arrival_timing import _join_arrival_segments, _split_arrival_segments

    if positions.ndim != 3 or min(positions.shape) < 1 or positions.shape[1] < 2:
        raise ValueError("positions must have shape (B >= 1, N >= 2, J >= 1)")
    lengths = _tensor_path_lengths(
        path_lengths, positions.shape[0], positions.shape[1], positions.device
    )
    segments, segment_lengths, _, visits = _split_arrival_segments(
        positions, arrival_indices, lengths
    )
    q, qd, qdd, dt, success, _ = _retime_paths(
        segments,
        velocity_limits,
        acceleration_limits,
        path_lengths=segment_lengths,
        sample_count=None,
        sample_dt=sample_dt,
        grid_size=grid_size,
        output_dtype=output_dtype,
        preserve_waypoints=True,
    )
    joined = _join_arrival_segments(
        dict(positions=q, velocities=qd, accelerations=qdd, dt=dt, success=success),
        arrival_indices,
        visits,
        sample_dt,
    )
    # Keep the public failed/stationary quantity contract independent of the
    # legacy planner adapter's one-sample empty-phase representation.
    if joined["positions"].shape[1] == 1:
        for name in ("positions", "velocities", "accelerations", "dt"):
            value = joined[name]
            joined[name] = torch.cat(
                (value, value if name == "positions" else torch.zeros_like(value)), 1
            )
    lengths = torch.where(joined["success"], joined["valid_lengths"].clamp_min(2), 0)
    return (
        joined["positions"],
        joined["velocities"],
        joined["accelerations"],
        joined["dt"],
        joined["success"],
        lengths,
        joined["waypoint_indices"],
    )


def retime_synchronized_joint_paths(
    positions: Mapping[str, torch.Tensor],
    velocity_limits: Mapping[str, _Limits],
    acceleration_limits: Mapping[str, _Limits],
    arrival_indices: torch.Tensor,
    *,
    sample_dt: float,
    path_lengths: torch.Tensor | None = None,
    grid_size: int = 100,
    output_dtype: torch.dtype | None = None,
) -> dict[str, _ArrivalPath]:
    """Solve one shared time law for named parts and synchronized arrival events.

    All parts use the same source sample grid and valid prefix, while their
    joint counts and signed limits can differ. Joint columns and corresponding
    limits are concatenated for one joint-path solve, then split by the original
    part order. Individual part trajectories are never timed independently.

    Args:
        positions: Nonempty mapping of part names to ``(B,N,J_part)`` tensors.
            All paths must share batch/sample dimensions, device and dtype.
        velocity_limits: Limits per part; keys exactly match ``positions``.
        acceleration_limits: Acceleration limits with the same part keys.
        arrival_indices: One shared ``(B,K)`` source boundary table. Callers
            establish event correspondence and source-grid synchronization.
            Waiting parts must already hold their position through a boundary;
            this function cannot infer missing timing or task coordination.
        sample_dt: Upper bound on solved sample spacing in seconds.
        path_lengths: Shared valid source-prefix lengths ``(B,)``.
        grid_size: Minimum solver grid size, at least three.
        output_dtype: Optional output precision as in the single-path API.

    Returns:
        Mapping in input part order to the seven-tensor result of
        :func:`retime_joint_paths_at_arrivals`. All parts share ``dt``, success,
        lengths and arrival-index tensors; q/qd/qdd use their own joint columns.
        Failure in any part fails the whole synchronized row. Tensors remain
        valid across subsequent calls, but shared clock metadata is not copied
        per part and must be treated as read-only.

    Raises:
        ValueError: Missing/mismatched parts, sample grids, precision or limits.
    """
    if not positions or any(
        not isinstance(name, str) or not name for name in positions
    ):
        raise ValueError("positions requires nonempty named parts")
    if set(velocity_limits) != set(positions) or set(acceleration_limits) != set(
        positions
    ):
        raise ValueError(
            "Every part requires matching velocity and acceleration limits"
        )
    first = next(iter(positions.values()))
    if not isinstance(first, torch.Tensor) or first.ndim != 3:
        raise ValueError("Every part must have shape (B,N,J_part)")
    for value in positions.values():
        if (
            not isinstance(value, torch.Tensor)
            or value.ndim != 3
            or value.shape[:2] != first.shape[:2]
            or value.shape[-1] < 1
            or value.dtype != first.dtype
            or value.device != first.device
        ):
            raise ValueError("Parts must share a source sample grid, dtype and device")
    sizes = [value.shape[-1] for value in positions.values()]
    bounds = [
        torch.cat(
            [
                _tensor_limits(limits[name], size, first.device)
                for name, size in zip(positions, sizes, strict=True)
            ]
        )
        for limits in (velocity_limits, acceleration_limits)
    ]
    q, qd, qdd, dt, success, lengths, arrivals = retime_joint_paths_at_arrivals(
        torch.cat(tuple(positions.values()), -1),
        *bounds,
        arrival_indices,
        sample_dt=sample_dt,
        path_lengths=path_lengths,
        grid_size=grid_size,
        output_dtype=output_dtype,
    )
    return {
        name: (part_q, part_qd, part_qdd, dt, success, lengths, arrivals)
        for name, part_q, part_qd, part_qdd in zip(
            positions,
            q.split(sizes, -1),
            qd.split(sizes, -1),
            qdd.split(sizes, -1),
            strict=True,
        )
    }
