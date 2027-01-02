# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers.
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

"""Regulation hoop geometry, vectorized scoring, and 3D ballistic solvers."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
import torch

from embodichain.utils import configclass

__all__ = [
    "HoopGeometryCfg",
    "ShotScoreTracker",
    "SHOT_TYPE_NONE",
    "SHOT_TYPE_SWISH",
    "SHOT_TYPE_RIM_IN",
    "SHOT_TYPE_BANK",
    "audit_ballistic_shot",
    "compute_min_rim_clearance_m",
    "sample_shooting_spots",
    "solve_ballistic_velocity",
    "solve_bank_shot_velocity",
    "solve_pass_velocity",
]

SHOT_TYPE_NONE = 0
SHOT_TYPE_SWISH = 1
SHOT_TYPE_RIM_IN = 2
SHOT_TYPE_BANK = 3


@configclass
class HoopGeometryCfg:
    """Regulation FIBA/NBA basketball hoop and court reference dimensions.

    The hoop faces ``-X`` so shooters stand on the ``-X`` half-court looking
    toward ``+X``. All dimensions are in metres.
    """

    rim_center: tuple[float, float, float] = (0.0, 0.0, 3.05)
    """World/arena position of the center of the hoop rim opening."""

    rim_inner_radius: float = 0.2286
    """Inner radius of the regulation 18-inch (0.4572 m) rim opening."""

    rim_tube_radius: float = 0.010
    """Cross-sectional radius of the steel rim ring."""

    rim_segments: int = 16
    """Number of convex collision segments approximating the hollow ring."""

    ball_radius: float = 0.1213
    """Radius of a regulation Size 7 basketball (diameter 24.26 cm)."""

    ball_mass: float = 0.62
    """Mass of a regulation Size 7 basketball [kg]."""

    backboard_offset_x: float = 0.38
    """Horizontal distance from rim center to the front face of the backboard."""

    backboard_width: float = 1.83
    """Regulation backboard width along Y."""

    backboard_height: float = 1.07
    """Regulation backboard height along Z."""

    backboard_thickness: float = 0.05
    """Backboard thickness along X."""

    backboard_bottom_z: float = 2.90
    """Height of the bottom edge of the backboard (rim sits 0.15 m above)."""

    stanchion_x: float = 1.45
    """Horizontal X position of the vertical support stanchion behind baseline."""

    free_throw_distance: float = 4.60
    """Regulation distance from rim center to the free-throw line [m]."""

    @property
    def backboard_front_x(self) -> float:
        """X coordinate of the front striking face of the backboard."""
        return self.rim_center[0] + self.backboard_offset_x

    @property
    def backboard_center(self) -> tuple[float, float, float]:
        """Center coordinates of the backboard collision box."""
        return (
            self.backboard_front_x + 0.5 * self.backboard_thickness,
            self.rim_center[1],
            self.backboard_bottom_z + 0.5 * self.backboard_height,
        )

    @property
    def rim_center_radius(self) -> float:
        """Radius from rim center to the centerline of the steel tube."""
        return self.rim_inner_radius + self.rim_tube_radius


class ShotScoreTracker:
    """Vectorized GPU/CPU basketball shot & scoring detector.

    Detects clean downward crossings of the horizontal rim plane ``z = rim_z``
    using linear interpolation between consecutive ball positions so high-speed
    entries at 50 Hz cannot tunnel past the scoring plane.
    """

    def __init__(
        self,
        num_envs: int,
        hoop: HoopGeometryCfg,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.num_envs = int(num_envs)
        self.hoop = hoop
        self.device = torch.device(device)
        self._rim_center = torch.tensor(
            hoop.rim_center, dtype=torch.float32, device=self.device
        )
        self._prev_pos = torch.zeros(
            (self.num_envs, 3), dtype=torch.float32, device=self.device
        )
        self._prev_vel = torch.zeros(
            (self.num_envs, 3), dtype=torch.float32, device=self.device
        )
        self._has_prev = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.scored = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.just_scored = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._classification_finalized = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.touched_rim = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.touched_backboard = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.shot_type = torch.zeros(
            self.num_envs, dtype=torch.int64, device=self.device
        )
        self.apex_z = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self.min_rim_dist = torch.full(
            (self.num_envs,), float("inf"), dtype=torch.float32, device=self.device
        )
        self.crossing_radial_error = torch.full(
            (self.num_envs,), float("nan"), dtype=torch.float32, device=self.device
        )
        self.entry_angle_deg = torch.full(
            (self.num_envs,), float("nan"), dtype=torch.float32, device=self.device
        )

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Reset tracking state for all or selected environments."""
        if env_ids is None:
            self._prev_pos.zero_()
            self._prev_vel.zero_()
            self._has_prev.zero_()
            self.scored.zero_()
            self.just_scored.zero_()
            self._classification_finalized.zero_()
            self.touched_rim.zero_()
            self.touched_backboard.zero_()
            self.shot_type.zero_()
            self.apex_z.zero_()
            self.min_rim_dist.fill_(float("inf"))
            self.crossing_radial_error.fill_(float("nan"))
            self.entry_angle_deg.fill_(float("nan"))
            return

        idx = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if idx.numel() == 0:
            return
        self._prev_pos[idx] = 0.0
        self._prev_vel[idx] = 0.0
        self._has_prev[idx] = False
        self.scored[idx] = False
        self.just_scored[idx] = False
        self._classification_finalized[idx] = False
        self.touched_rim[idx] = False
        self.touched_backboard[idx] = False
        self.shot_type[idx] = SHOT_TYPE_NONE
        self.apex_z[idx] = 0.0
        self.min_rim_dist[idx] = float("inf")
        self.crossing_radial_error[idx] = float("nan")
        self.entry_angle_deg[idx] = float("nan")

    def update(
        self,
        ball_pos: torch.Tensor,
        ball_vel: torch.Tensor | None = None,
        *,
        rim_contact: torch.Tensor | None = None,
        backboard_contact: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Advance shot scoring metrics from current batched ball centers ``(N, 3)``."""
        pos = ball_pos.to(device=self.device, dtype=torch.float32)
        if pos.shape != (self.num_envs, 3):
            raise ValueError(
                f"Expected ball_pos shape ({self.num_envs}, 3), got {tuple(pos.shape)}."
            )

        if rim_contact is not None:
            self.touched_rim |= rim_contact.to(device=self.device, dtype=torch.bool)
        if backboard_contact is not None:
            self.touched_backboard |= backboard_contact.to(
                device=self.device, dtype=torch.bool
            )

        # Substep-resilient geometric rebound check for brief (<20 ms) backboard strikes.
        if ball_vel is not None:
            vel = ball_vel.to(device=self.device, dtype=torch.float32)
            strike_x = self.hoop.backboard_front_x - self.hoop.ball_radius
            near_bb_x = (
                torch.maximum(pos[:, 0], self._prev_pos[:, 0]) >= strike_x - 0.14
            )
            in_bb_y = (
                torch.abs(pos[:, 1] - self.hoop.rim_center[1])
                <= 0.5 * self.hoop.backboard_width + self.hoop.ball_radius
            )
            in_bb_z = (
                pos[:, 2] >= self.hoop.backboard_bottom_z - self.hoop.ball_radius
            ) & (
                pos[:, 2]
                <= self.hoop.backboard_bottom_z
                + self.hoop.backboard_height
                + self.hoop.ball_radius
            )
            vx_reversed = (
                self._has_prev & (self._prev_vel[:, 0] > 0.4) & (vel[:, 0] < -0.2)
            )
            self.touched_backboard |= near_bb_x & in_bb_y & in_bb_z & vx_reversed
            self._prev_vel.copy_(vel)

        self.apex_z = torch.maximum(self.apex_z, pos[:, 2])
        rim_dist = torch.linalg.norm(pos - self._rim_center.unsqueeze(0), dim=-1)
        self.min_rim_dist = torch.minimum(self.min_rim_dist, rim_dist)

        rim_z = self._rim_center[2]
        prev_z = self._prev_pos[:, 2]
        curr_z = pos[:, 2]
        dz = curr_z - prev_z

        crossed_down = (
            self._has_prev & (prev_z >= rim_z) & (curr_z < rim_z) & (dz < -1e-6)
        )
        alpha = torch.where(
            crossed_down,
            (rim_z - prev_z) / torch.where(crossed_down, dz, torch.ones_like(dz)),
            torch.zeros_like(dz),
        ).clamp(0.0, 1.0)
        cross_xy = self._prev_pos[:, :2] + alpha.unsqueeze(-1) * (
            pos[:, :2] - self._prev_pos[:, :2]
        )
        radial_err = torch.linalg.norm(
            cross_xy - self._rim_center[:2].unsqueeze(0), dim=-1
        )

        # Effective scoring opening: ball center inside the physical rim ring.
        inside_rim = radial_err <= self.hoop.rim_inner_radius
        newly_scored = crossed_down & inside_rim & (~self.scored)

        horiz_step = torch.linalg.norm(pos[:, :2] - self._prev_pos[:, :2], dim=-1)
        angle_deg = torch.rad2deg(
            torch.atan2(-dz.clamp(max=0.0), horiz_step.clamp(min=1e-6))
        )

        self.just_scored = newly_scored
        self.scored |= newly_scored
        self.crossing_radial_error = torch.where(
            newly_scored, radial_err, self.crossing_radial_error
        )
        self.entry_angle_deg = torch.where(
            newly_scored, angle_deg, self.entry_angle_deg
        )

        classified = torch.where(
            self.touched_backboard,
            torch.full_like(self.shot_type, SHOT_TYPE_BANK),
            torch.where(
                self.touched_rim,
                torch.full_like(self.shot_type, SHOT_TYPE_RIM_IN),
                torch.full_like(self.shot_type, SHOT_TYPE_SWISH),
            ),
        )
        # Keep shot classification open after crossing the rim plane until the
        # ball physically clears the rim torus so post-plane grazing contacts
        # update SWISH -> RIM_IN, then lock before any later floor bounce.
        can_classify = self.scored & (~self._classification_finalized)
        self.shot_type = torch.where(can_classify, classified, self.shot_type)
        clear_z = rim_z - self.hoop.ball_radius - self.hoop.rim_tube_radius
        horiz_rim_dist = torch.linalg.norm(
            pos[:, :2] - self._rim_center[:2].unsqueeze(0), dim=-1
        )
        rim_outer_radius = self.hoop.rim_center_radius + self.hoop.rim_tube_radius
        cleared_rim = (curr_z <= clear_z) | (
            horiz_rim_dist > rim_outer_radius + self.hoop.ball_radius + 0.05
        )
        self._classification_finalized |= can_classify & cleared_rim

        self._prev_pos.copy_(pos)
        self._has_prev.fill_(True)

        return {
            "scored": self.scored,
            "just_scored": self.just_scored,
            "shot_type": self.shot_type,
            "apex_z": self.apex_z,
            "min_rim_dist": self.min_rim_dist,
            "crossing_radial_error": self.crossing_radial_error,
            "entry_angle_deg": self.entry_angle_deg,
        }


def solve_ballistic_velocity(
    start_pos: torch.Tensor,
    target_pos: torch.Tensor,
    *,
    entry_angle_deg: float | torch.Tensor = 50.0,
    gravity: float = 9.81,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 3D launch velocity to enter ``target_pos`` at ``entry_angle_deg``.

    Args:
        start_pos: Launch positions with shape ``(N, 3)`` or ``(3,)``.
        target_pos: Target positions with shape ``(N, 3)`` or ``(3,)``.
        entry_angle_deg: Desired downward entry angle from horizontal [deg].
        gravity: Positive gravitational acceleration magnitude [m/s^2].

    Returns:
        ``(velocity, flight_time)`` where ``velocity`` matches ``start_pos`` shape
        and ``flight_time`` has shape ``(N,)`` or scalar.
    """
    squeeze = start_pos.ndim == 1
    p0 = start_pos.reshape(-1, 3).to(dtype=torch.float32)
    p1 = target_pos.reshape(-1, 3).to(device=p0.device, dtype=torch.float32)
    if p1.shape[0] == 1 and p0.shape[0] > 1:
        p1 = p1.expand_as(p0)

    delta_xy = p1[:, :2] - p0[:, :2]
    horiz_dist = torch.linalg.norm(delta_xy, dim=-1).clamp(min=1e-4)
    delta_z = p1[:, 2] - p0[:, 2]

    theta = torch.deg2rad(
        torch.as_tensor(entry_angle_deg, device=p0.device, dtype=torch.float32)
    )
    rhs = delta_z + horiz_dist * torch.tan(theta)
    if torch.any(rhs <= 1e-4):
        raise ValueError(
            "Entry angle is too shallow to reach target_pos under gravity."
        )

    flight_time = torch.sqrt(2.0 * rhs / float(gravity))
    v_xy = delta_xy / flight_time.unsqueeze(-1)
    v_z = (delta_z + 0.5 * float(gravity) * flight_time * flight_time) / flight_time
    velocity = torch.cat((v_xy, v_z.unsqueeze(-1)), dim=-1)
    if squeeze:
        return velocity[0], flight_time[0]
    return velocity, flight_time


def solve_bank_shot_velocity(
    start_pos: torch.Tensor,
    hoop: HoopGeometryCfg,
    *,
    entry_angle_deg: float = 48.0,
    effective_restitution: float = 0.72,
    gravity: float = 9.81,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute launch velocity for a backboard bank shot into the hoop center.

    Uses the mirror-image virtual target behind the backboard striking plane
    ``x = backboard_front_x - ball_radius`` scaled by ``1 / effective_restitution``.
    """
    squeeze = start_pos.ndim == 1
    p0 = start_pos.reshape(-1, 3).to(dtype=torch.float32)
    strike_x = hoop.backboard_front_x - hoop.ball_radius
    rebound_dx = strike_x - hoop.rim_center[0]
    if rebound_dx <= 0.0:
        raise ValueError("Backboard striking plane must lie behind rim_center[0].")

    virtual_target = torch.tensor(
        [
            strike_x + rebound_dx / float(effective_restitution),
            hoop.rim_center[1],
            hoop.rim_center[2],
        ],
        device=p0.device,
        dtype=torch.float32,
    )
    vel, flight_time = solve_ballistic_velocity(
        p0, virtual_target, entry_angle_deg=entry_angle_deg, gravity=gravity
    )
    if squeeze:
        return vel[0], flight_time[0]
    return vel, flight_time


def solve_pass_velocity(
    passer_pos: torch.Tensor,
    catch_pos: torch.Tensor,
    *,
    flight_time: float = 0.72,
    gravity: float = 9.81,
) -> torch.Tensor:
    """Compute initial velocity to toss a ball from ``passer_pos`` to ``catch_pos``."""
    if flight_time <= 0.0:
        raise ValueError("flight_time must be positive.")
    squeeze = passer_pos.ndim == 1
    p0 = passer_pos.reshape(-1, 3).to(dtype=torch.float32)
    p1 = catch_pos.reshape(-1, 3).to(device=p0.device, dtype=torch.float32)
    if p1.shape[0] == 1 and p0.shape[0] > 1:
        p1 = p1.expand_as(p0)

    t = float(flight_time)
    v_xy = (p1[:, :2] - p0[:, :2]) / t
    v_z = (p1[:, 2] - p0[:, 2] + 0.5 * float(gravity) * t * t) / t
    vel = torch.cat((v_xy, v_z.unsqueeze(-1)), dim=-1)
    return vel[0] if squeeze else vel


def sample_shooting_spots(
    num_envs: int,
    hoop: HoopGeometryCfg,
    *,
    radius_range: tuple[float, float] = (2.0, 4.6),
    angle_range_deg: tuple[float, float] = (-60.0, 60.0),
    robot_root_z: float = 0.79,
    deterministic_grid: bool = False,
    generator: torch.Generator | None = None,
    device: str | torch.device = "cuda:0",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample multi-spot robot root poses facing the hoop on the ``-X`` half-court.

    Args:
        num_envs: Number of environments/spots to generate.
        hoop: Hoop geometry defining the target origin in XY.
        radius_range: Min/max horizontal distance from rim center [m].
        angle_range_deg: Azimuth spread around the ``-X`` free-throw axis [deg].
        robot_root_z: Standing pelvis height [m].
        deterministic_grid: If True, spreads spots evenly across angles & distances
            (useful for deterministic multi-spot visual showcases).
        generator: Optional PyTorch random generator.
        device: Output tensor device.

    Returns:
        ``(root_pose_xyzw, distance, azimuth_rad)`` where ``root_pose_xyzw`` has
        shape ``(num_envs, 7)`` in EmbodiChain ``(x, y, z, qx, qy, qz, qw)`` order.
    """
    dev = torch.device(device)
    r_min, r_max = radius_range
    a_min, a_max = math.radians(angle_range_deg[0]), math.radians(angle_range_deg[1])

    if deterministic_grid:
        if num_envs == 1:
            radii = torch.tensor([0.5 * (r_min + r_max)], device=dev)
            azimuth = torch.tensor([0.5 * (a_min + a_max)], device=dev)
        else:
            azimuth = torch.linspace(a_min, a_max, num_envs, device=dev)
            # Alternate mid-range and free-throw distances across the arc.
            t = torch.linspace(0.0, 1.0, num_envs, device=dev)
            radii = r_min + (r_max - r_min) * (0.5 - 0.5 * torch.cos(math.pi * 2.0 * t))
    else:
        u_r = torch.rand(num_envs, generator=generator, device=dev)
        u_a = torch.rand(num_envs, generator=generator, device=dev)
        radii = r_min + (r_max - r_min) * u_r
        azimuth = a_min + (a_max - a_min) * u_a

    # Shooters stand on the -X side of the rim; azimuth=0 is straight free-throw line.
    x = hoop.rim_center[0] - radii * torch.cos(azimuth)
    y = hoop.rim_center[1] + radii * torch.sin(azimuth)
    z = torch.full_like(x, float(robot_root_z))

    # Yaw rotates robot +X forward axis directly toward rim center.
    yaw = torch.atan2(hoop.rim_center[1] - y, hoop.rim_center[0] - x)
    half_yaw = 0.5 * yaw
    qx = torch.zeros_like(yaw)
    qy = torch.zeros_like(yaw)
    qz = torch.sin(half_yaw)
    qw = torch.cos(half_yaw)
    root_pose = torch.stack((x, y, z, qx, qy, qz, qw), dim=-1)
    return root_pose, radii, azimuth


def compute_min_rim_clearance_m(
    ball_pos_xyz: np.ndarray,
    hoop: HoopGeometryCfg,
) -> float:
    """Compute minimum signed surface clearance [m] between a basketball trajectory and rim torus.

    Positive values indicate zero ball-to-rim overlap (clean swish clearance);
    negative values indicate overlap/contact with the rim torus cross-section.

    Args:
        ball_pos_xyz: Ball center trajectory shaped ``(T, 3)`` or ``(3,)`` in world coordinates.
        hoop: Regulation hoop geometry defining rim center, inner radius, tube radius,
            and ball radius.

    Returns:
        Minimum signed surface clearance in metres across all samples in ``ball_pos_xyz``.
    """
    pts = np.asarray(ball_pos_xyz, dtype=np.float64).reshape(-1, 3)
    rim_c = np.asarray(hoop.rim_center, dtype=np.float64)
    ring_r = float(hoop.rim_inner_radius + hoop.rim_tube_radius)
    combined_r = float(hoop.ball_radius + hoop.rim_tube_radius)
    radial = np.hypot(pts[:, 0] - rim_c[0], pts[:, 1] - rim_c[1])
    torus_dist = np.hypot(radial - ring_r, pts[:, 2] - rim_c[2])
    return float((torus_dist - combined_r).min())


def audit_ballistic_shot(
    release_pos: Sequence[float] | np.ndarray,
    release_vel: Sequence[float] | np.ndarray,
    hoop: HoopGeometryCfg,
    *,
    gravity: float = 9.81,
    samples_near_rim: int = 401,
) -> dict[str, Any]:
    """Audit an analytical ballistic arc against the regulation rim torus geometry.

    Evaluates signed height error at the rim-center vertical plane, descending
    rim-plane crossing radial error, entry angle, apex height, and minimum
    surface clearance to the hoop rim torus.

    Args:
        release_pos: Ball center ``(3,)`` at release [m].
        release_vel: Ball linear velocity ``(3,)`` at release [m/s].
        hoop: Target hoop geometry.
        gravity: Downward gravitational acceleration magnitude [m/s²].
        samples_near_rim: Dense time samples around rim arrival for clearance search.

    Returns:
        Dictionary with ``signed_height_error_m``, ``crossing_radial_error_m``,
        ``entry_angle_deg``, ``apex_z_m``, ``min_rim_clearance_m``, and
        ``downward_through_rim``.
    """
    p0 = np.asarray(release_pos, dtype=np.float64).reshape(3)
    v0 = np.asarray(release_vel, dtype=np.float64).reshape(3)
    rim_c = np.asarray(hoop.rim_center, dtype=np.float64)
    g = float(gravity)

    d_xy = rim_c[:2] - p0[:2]
    d_norm = float(np.linalg.norm(d_xy))
    v_xy_norm = float(np.linalg.norm(v0[:2]))
    t_center = d_norm / max(v_xy_norm, 1e-6)
    z_at_center = float(p0[2] + v0[2] * t_center - 0.5 * g * t_center * t_center)
    signed_height_err = z_at_center - float(rim_c[2])

    # Descending root of z(t) = rim_z: 0.5*g*t^2 - v0_z*t + (rim_z - p0_z) = 0
    disc = v0[2] * v0[2] - 2.0 * g * (rim_c[2] - p0[2])
    apex_z = float(p0[2] + max(0.0, v0[2]) ** 2 / (2.0 * g))
    t_cross: float | None = None
    crossing_dr: float | None = None
    entry_deg: float | None = None
    if disc >= 0.0:
        t_cand = (v0[2] + math.sqrt(disc)) / g
        if t_cand > 0.0:
            t_cross = float(t_cand)
            p_cross = p0 + v0 * t_cross - np.array([0.0, 0.0, 0.5 * g * t_cross**2])
            crossing_dr = float(np.linalg.norm(p_cross[:2] - rim_c[:2]))
            vz_cross = float(v0[2] - g * t_cross)
            entry_deg = float(math.degrees(math.atan2(-vz_cross, max(v_xy_norm, 1e-6))))

    t_ref = t_cross if t_cross is not None else t_center
    t_lo = max(0.0, t_ref - 0.16)
    t_hi = t_ref + 0.16
    ts = np.linspace(t_lo, t_hi, max(17, int(samples_near_rim)), dtype=np.float64)
    arc = (
        p0[None, :]
        + ts[:, None] * v0[None, :]
        - np.array([[0.0, 0.0, 0.5 * g]]) * (ts[:, None] ** 2)
    )
    min_clearance = compute_min_rim_clearance_m(arc, hoop)
    swish_ok = bool(
        t_cross is not None
        and crossing_dr is not None
        and crossing_dr < max(0.0, hoop.rim_inner_radius - hoop.ball_radius)
        and min_clearance > 0.0
        and entry_deg is not None
        and entry_deg > 0.0
    )
    return {
        "signed_height_error_m": signed_height_err,
        "crossing_radial_error_m": crossing_dr,
        "entry_angle_deg": entry_deg,
        "apex_z_m": apex_z,
        "min_rim_clearance_m": min_clearance,
        "downward_through_rim": swish_ok,
    }
