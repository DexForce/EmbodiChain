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

if TYPE_CHECKING:
    from ._model import TaskConfig


def _tracking_window(
    target: Mapping[str, torch.Tensor | bool],
    q: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Normalize one named target per row, without reading device values."""
    batch, joints = q.shape
    window: dict[str, torch.Tensor] = {}
    fields = (
        ("target_position", "position_required", 3),
        ("target_quaternion", "orientation_required", 4),
        ("target_joint_position", "joint_required", joints),
    )

    def mask(name: str, default: bool) -> torch.Tensor:
        value = target.get(name, default)
        if isinstance(value, bool):
            return torch.full((batch, 1), value, dtype=torch.bool, device=q.device)
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.bool
            or value.shape not in ((batch,), (batch, 1))
        ):
            raise ValueError(f"{name} must be a bool or a boolean (B,) or (B,1) tensor")
        return value.reshape(batch, 1)

    if not any(name in target for name, _, _ in fields):
        raise ValueError("Provide a position, quaternion or joint target")
    for name, required, width in fields:
        if name in target:
            value = target[name]
            if not isinstance(value, torch.Tensor) or value.shape not in (
                (batch, width),
                (batch, 1, width),
            ):
                raise ValueError(f"{name} must have shape (B,{width}) or (B,1,{width})")
            window[name] = value.reshape(batch, 1, width)
        else:
            if target.get(required, False) is not False:
                raise ValueError(f"{required} requires {name}")
            window[name] = q.new_zeros((batch, 1, width))
            if name == "target_quaternion":
                window[name][..., 3] = 1
        window[required] = mask(required, name in target)
    window["valid"] = mask("valid", True)
    window["stop_required"] = mask("stop_required", False)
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
) -> dict[str, torch.Tensor]:
    """Gather the current model window without indexing beyond the waypoint storage."""
    slots = index[:, None] + offsets
    valid = slots < count[:, None]
    safe = slots.clamp_max(position.shape[1] - 1)[..., None]

    def gather(values: torch.Tensor) -> torch.Tensor:
        return values.gather(1, safe.expand(-1, -1, values.shape[-1]))

    required = gather(mask) & valid[..., None]
    return {
        "target_position": gather(position),
        "target_quaternion": gather(quaternion),
        "target_joint_position": gather(joints),
        "valid": valid,
        "position_required": required[..., 0],
        "orientation_required": required[..., 1],
        "joint_required": required[..., 2],
        "stop_required": valid,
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
    speed_ok = (~stop_req) | (v.abs().amax(dim=-1) <= cfg.stop_velocity_tolerance_rad_s)
    return (
        valid
        & (pos_err <= cfg.position_tolerance_m)
        & (ori_err <= cfg.orientation_tolerance_rad)
        & (jnt_err <= cfg.joint_tolerance_rad)
        & speed_ok
    )


def _upsample_positions(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    lengths: torch.Tensor,
    arrivals: torch.Tensor,
    completions: torch.Tensor,
    control_dt_s: float,
    sample_dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ratio = control_dt_s / sample_dt
    substeps = int(round(ratio))
    if substeps < 1 or abs(ratio - substeps) > 1e-6:
        raise ValueError(
            f"control_dt_s ({control_dt_s}) must be an integer multiple of sample_dt ({sample_dt})"
        )
    if substeps == 1 or positions.shape[1] <= 1:
        return positions, lengths, arrivals, completions
    batch, num_knots, dof = positions.shape
    q64 = positions.to(torch.float64)
    v64 = velocities.to(torch.float64)
    steps = num_knots - 1
    out_count = steps * substeps + 1

    q0, v0, v1 = q64[:, :-1, None, :], v64[:, :-1, None, :], v64[:, 1:, None, :]
    accel = (v1 - v0) / control_dt_s
    tau = (
        torch.arange(substeps, device=q64.device, dtype=torch.float64)[
            None, None, :, None
        ]
        * sample_dt
    )
    out_q = torch.empty((batch, out_count, dof), device=q64.device, dtype=torch.float64)
    out_q[:, :-1] = (q0 + v0 * tau + 0.5 * accel * (tau * tau)).reshape(
        batch, steps * substeps, dof
    )
    out_q[:, -1] = q64[:, -1]

    new_lengths = torch.where(lengths > 0, (lengths - 1) * substeps + 1, lengths)
    valid_mask = (
        torch.arange(out_count, device=q64.device)[None, :] < new_lengths[:, None]
    )
    terminal_q = out_q.gather(
        1, (new_lengths - 1).clamp_min(0)[:, None, None].expand(batch, 1, dof)
    )
    out_q = torch.where(valid_mask[..., None], out_q, terminal_q).to(positions.dtype)
    return (
        out_q,
        new_lengths,
        torch.where(arrivals >= 0, arrivals * substeps, arrivals),
        torch.where(completions >= 0, completions * substeps, completions),
    )
