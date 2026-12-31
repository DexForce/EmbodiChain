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

"""Stateless helpers for packing, checking and sampling NMG waypoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from ._kinodynamics import _substep_count

if TYPE_CHECKING:
    from ._model import TaskConfig


def _tracking_window(
    target: Mapping[str, torch.Tensor | bool],
    q: torch.Tensor,
    window_capacity: int = 1,
) -> dict[str, torch.Tensor]:
    """Pack each supplied modality once, keeping all padding inactive."""
    batch, joints = q.shape
    fields = (
        ("target_position", "position_required", 3),
        ("target_quaternion", "orientation_required", 4),
        ("target_joint_position", "joint_required", joints),
    )
    supplied: dict[str, torch.Tensor] = {}
    for name, _, width in fields:
        if name not in target:
            continue
        value = target[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or value.device != q.device
            or value.ndim not in (2, 3)
            or value.shape[0] != batch
            or value.shape[-1] != width
        ):
            raise ValueError(
                f"{name} must be float32 (B,{width}) or (B,C,{width}) on the model device"
            )
        supplied[name] = value.unsqueeze(1) if value.ndim == 2 else value
    if not supplied:
        raise ValueError("Provide a position, quaternion or joint target")
    slots = max(value.shape[1] for value in supplied.values())
    if not 1 <= slots <= window_capacity:
        raise ValueError(
            f"Target slot count ({slots}) must fit window_capacity ({window_capacity})"
        )

    def mask(name: str, count: int, default: bool) -> torch.Tensor:
        # A row flag applies to the supplied slots only. For example a single
        # orientation paired with two positions constrains just the first pose.
        flag = target.get(name, default)
        if isinstance(flag, bool):
            result = torch.full((batch, count), flag, dtype=torch.bool, device=q.device)
        elif (
            isinstance(flag, torch.Tensor)
            and flag.dtype == torch.bool
            and flag.device == q.device
            and flag.shape in ((batch,), (batch, 1), (batch, slots))
        ):
            if flag.shape == (batch, slots):
                result = flag[:, :count]
            else:
                result = flag.reshape(batch, 1).expand(batch, count)
        else:
            raise ValueError(
                f"{name} must be a bool or boolean (B,), (B,1) or (B,{slots}) tensor on the model device"
            )
        if count < window_capacity:
            return torch.nn.functional.pad(
                result, (0, window_capacity - count), value=False
            )
        return result

    window: dict[str, torch.Tensor] = {}
    for name, required, width in fields:
        data = supplied.get(name)
        count = data.shape[1] if data is not None else 0
        if data is None:
            if target.get(required, False) is not False:
                raise ValueError(f"{required} requires {name}")
            window[required] = torch.zeros(
                (batch, window_capacity), dtype=torch.bool, device=q.device
            )
        else:
            if count not in (1, slots):
                raise ValueError(f"{name} must have 1 or {slots} slots")
            window[required] = mask(required, count, True)
        if count < window_capacity:
            pad = q.new_zeros((batch, window_capacity - count, width))
            if name == "target_quaternion":
                pad[..., 3] = 1.0
            data = pad if data is None else torch.cat((data, pad), dim=1)
        assert data is not None
        window[name] = data
    window["valid"] = mask("valid", slots, True)
    window["stop_required"] = mask("stop_required", slots, False)
    unknown = target.keys() - window.keys()
    if unknown:
        raise ValueError(f"Unknown NMG target fields: {sorted(unknown)}")
    return window


def _pack_waypoints(
    targets: Sequence[Mapping[str, torch.Tensor | bool]], q: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack named stops once. A waypoint has a target for every row."""
    if not targets:
        raise ValueError("targets must contain at least one waypoint")
    if any("valid" in target or "stop_required" in target for target in targets):
        raise ValueError(
            "Fixed waypoints are valid stops. Use step() for valid or stop_required flags"
        )
    windows = [_tracking_window(target, q) for target in targets]

    def stack(name: str) -> torch.Tensor:
        return torch.cat([window[name] for window in windows], dim=1)

    return (
        stack("target_position"),
        stack("target_quaternion"),
        stack("target_joint_position"),
        torch.stack(
            [
                stack(f"{name}_required")
                for name in ("position", "orientation", "joint")
            ],
            dim=-1,
        ),
        torch.full((len(q),), len(targets), dtype=torch.long, device=q.device),
    )


def _group_indices(
    groups: Sequence[Sequence[int]] | None,
    counts: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Map groups to padded row indices and each row back to its group."""
    if groups is None:
        return None
    if any(not group for group in groups) or sorted(
        row for group in groups for row in group
    ) != list(range(len(counts))):
        raise ValueError(
            "Waypoint groups must partition the batch into nonempty groups"
        )
    width = max(map(len, groups))
    if width == 1:
        return None
    members, owner = [], [0] * len(counts)
    for index, group in enumerate(groups):
        if any(counts[row] != counts[group[0]] for row in group):
            raise ValueError("Synchronized rows must have equal goal counts")
        # Repeating one member leaves the all-arrived reduction unchanged.
        members.append([*group, *([group[0]] * (width - len(group)))])
        for row in group:
            owner[row] = index
    return torch.tensor(members, device=device), torch.tensor(owner, device=device)


def _goal_window(
    index: torch.Tensor,
    offsets: torch.Tensor,
    count: torch.Tensor,
    position: torch.Tensor,
    quaternion: torch.Tensor,
    joints: torch.Tensor,
    mask: torch.Tensor,
    stop_required: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Gather the current model window without indexing beyond the waypoint storage."""
    slots = index[:, None] + offsets
    valid = slots < count[:, None]
    safe_idx = slots.clamp_max(position.shape[1] - 1)
    safe = safe_idx[..., None]

    def gather(values: torch.Tensor) -> torch.Tensor:
        return values.gather(1, safe.expand(-1, -1, values.shape[-1]))

    required = gather(mask) & valid[..., None]
    stop_win = (
        valid if stop_required is None else (stop_required.gather(1, safe_idx) & valid)
    )
    return {
        "target_position": gather(position),
        "target_quaternion": gather(quaternion),
        "target_joint_position": gather(joints),
        "valid": valid,
        "position_required": required[..., 0],
        "orientation_required": required[..., 1],
        "joint_required": required[..., 2],
        "stop_required": stop_win,
    }


def _goal_reached(
    q: torch.Tensor,
    v: torch.Tensor,
    tcp_pos: torch.Tensor,
    tcp_quat: torch.Tensor,
    win: dict[str, torch.Tensor],
    cfg: TaskConfig,
) -> torch.Tensor:
    valid = win["valid"][:, 0]
    pos_req = win["position_required"][:, 0] & valid
    ori_req = win["orientation_required"][:, 0] & valid
    jnt_req = win["joint_required"][:, 0] & valid
    stop_req = win["stop_required"][:, 0] & valid

    pos_err = torch.linalg.vector_norm(
        torch.where(pos_req[:, None], tcp_pos - win["target_position"][:, 0], 0.0),
        dim=-1,
    )
    ident = torch.zeros_like(tcp_quat)
    ident[:, 3] = 1.0
    q1 = torch.where(ori_req[:, None], tcp_quat, ident)
    q2 = torch.where(ori_req[:, None], win["target_quaternion"][:, 0], ident)
    aligned = q2 * torch.where((q1 * q2).sum(dim=-1, keepdim=True) >= 0, 1.0, -1.0)
    ori_err = 4.0 * torch.atan2(
        torch.linalg.vector_norm(q1 - aligned, dim=-1),
        torch.linalg.vector_norm(q1 + aligned, dim=-1),
    )
    jnt_err = (
        torch.where(jnt_req[:, None], q - win["target_joint_position"][:, 0], 0.0)
        .abs()
        .amax(dim=-1)
    )
    pos_tol = (
        cfg.position_tolerance_m
        if cfg.pass_through_position_tolerance_m is None
        else torch.where(
            stop_req, cfg.position_tolerance_m, cfg.pass_through_position_tolerance_m
        )
    )
    ori_tol = (
        cfg.orientation_tolerance_rad
        if cfg.pass_through_orientation_tolerance_rad is None
        else torch.where(
            stop_req,
            cfg.orientation_tolerance_rad,
            cfg.pass_through_orientation_tolerance_rad,
        )
    )
    jnt_tol = (
        cfg.joint_tolerance_rad
        if cfg.pass_through_joint_tolerance_rad is None
        else torch.where(
            stop_req, cfg.joint_tolerance_rad, cfg.pass_through_joint_tolerance_rad
        )
    )
    speed_ok = (~stop_req) | (v.abs().amax(dim=-1) <= cfg.stop_velocity_tolerance_rad_s)
    return (
        valid
        & (pos_err <= pos_tol)
        & (ori_err <= ori_tol)
        & (jnt_err <= jnt_tol)
        & speed_ok
    )


def _interval_positions(
    q0: torch.Tensor,
    v0: torch.Tensor,
    v1: torch.Tensor,
    control_dt_s: float,
    times: torch.Tensor,
) -> torch.Tensor:
    """Sample trapezoidal integration for one tick or a batch of ticks."""
    q = q0.double().unsqueeze(-2)
    v = v0.double().unsqueeze(-2)
    accel = (v1.double().unsqueeze(-2) - v) / control_dt_s
    return (q + v * times + 0.5 * accel * times.square()).to(q0.dtype)


def _upsample_positions(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    lengths: torch.Tensor,
    control_dt_s: float,
    sample_dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    substeps = _substep_count(control_dt_s, sample_dt)
    if substeps == 1 or positions.shape[1] <= 1:
        return positions, lengths
    batch, num_knots, dof = positions.shape
    steps = num_knots - 1
    out_count = steps * substeps + 1
    tau = (
        torch.arange(substeps, device=positions.device, dtype=torch.float64)[:, None]
        * sample_dt
    )
    out_q = positions.new_empty((batch, out_count, dof))
    out_q[:, :-1] = _interval_positions(
        positions[:, :-1], velocities[:, :-1], velocities[:, 1:], control_dt_s, tau
    ).reshape(batch, steps * substeps, dof)
    out_q[:, -1] = positions[:, -1]

    new_lengths = torch.where(lengths > 0, (lengths - 1) * substeps + 1, lengths)
    valid_mask = (
        torch.arange(out_count, device=positions.device)[None, :] < new_lengths[:, None]
    )
    terminal_q = out_q.gather(
        1, (new_lengths - 1).clamp_min(0)[:, None, None].expand(batch, 1, dof)
    )
    return torch.where(valid_mask[..., None], out_q, terminal_q), new_lengths
