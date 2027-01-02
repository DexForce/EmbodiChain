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

"""Measured seating objectives and independent success tests for the spindle arm."""

from __future__ import annotations

from math import pi

import torch

__all__ = [
    "AXIAL_STEP",
    "SPIN_STEP",
    "deadline_score",
    "factory_terms",
    "insertion_score",
    "seat_test",
    "seating_bonus",
]


def seat_test(
    z: torch.Tensor,
    lateral: torch.Tensor,
    tilt: torch.Tensor,
    turn: torch.Tensor,
    thread: torch.Tensor,
    force: torch.Tensor,
    peak: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply strict, non-periodic turn bounds only to threaded parts."""
    aligned = (lateral < 0.00065) & (tilt < 0.045)
    engaged = z.abs() < torch.where(thread, 0.00035, 0.0008)
    turned = torch.where(
        thread,
        (turn > 1.8 * pi) & (turn < 2.2 * pi),
        torch.atan2(turn.sin(), turn.cos()).abs() < 0.05,
    )
    seated = aligned & engaged & turned
    grip = (force > 0.05).all(1)
    return grip, aligned, seated, seated & grip & (peak < 0.0008)


def factory_terms(
    base_error: torch.Tensor,
    axis_error: torch.Tensor,
    yaw: torch.Tensor,
    pitch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate Isaac Lab v3.0.0 NutThread in the fixed bolt's world-aligned frame."""
    xy = base_error[:, :2].norm(dim=1)
    z = base_error[:, 2]
    centered = xy < 0.0025
    engaged = centered & (z < 0.5 * pitch)
    valid = centered & (z < 0.375 * pitch) & (yaw < 0)
    # Four evenly spaced points on a 50 mm segment through each geometric base.
    outer = 0.025 * axis_error
    offsets = torch.stack((-outer, -outer / 3, outer / 3, outer), 1)
    distance = (base_error[:, None] + offsets).norm(dim=2).mean(1)

    def kernel(a: float, b: float) -> torch.Tensor:
        # Stable even when an ejected workpiece is far outside the workspace.
        t = torch.exp(-a * distance)
        return t / (1 + b * t + t.square())

    score = kernel(100, 2) + kernel(500, 2) + kernel(1500, 0)
    return valid, score + engaged + valid, xy


def seating_bonus(
    position: torch.Tensor,
    previous: torch.Tensor,
    base: torch.Tensor,
    pitch: torch.Tensor,
    turn: torch.Tensor,
    yaw: torch.Tensor,
    drive_z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Balance the two depth margins on the measured workpiece."""
    # Factory checks the base below the hand, whereas the original one-turn
    # check uses the carrier. Their intersection for upright M16 is just
    # -0.35 to -0.25 mm. A tilted part changes the available upper margin.
    z = position[:, 2]
    lower = z + 0.00035
    upper = 0.375 * pitch - base[:, 2]
    error = 0.5 * (lower - upper)
    drift = z - previous[:, 2]
    # Center the grip and the true nut base. A tilted tool can center one
    # while the other moves away. Keep an inward gradient off the axis.
    lateral = (position[:, :2] / 0.00065).square().sum(1)
    lateral = lateral + (base[:, :2] / 0.00065).square().sum(1)
    angle = ((turn - 2 * pi) / (0.2 * pi)).square()
    # A smooth, periodic lead-in to the signed wrist test avoids an angle
    # discontinuity and only earns substantial credit near one turn.
    aligned = torch.sigmoid(-yaw.sin() / 0.12)
    quality = (0.5 + 0.5 * aligned) / (1 + angle + 0.5 * lateral)

    def agreement(distance: torch.Tensor) -> torch.Tensor:
        return (1 + (distance / 0.0001).square()).reciprocal()

    # The legacy hold term treats any push below the one-turn zero as
    # overtravel. Include the requested axial displacement on its 32-step
    # horizon, since tool compliance initially hides motion of the carrier.
    forecast = error + 12 * drift + 32 * drive_z
    seat = 0.7 * agreement(error) + 0.3 * agreement(forecast)
    # An over-deep part can still earn both original binary milestones.
    excess = (-lower / 0.0001).relu()
    reward = (
        2 * quality * seat
        - 0.35 * torch.log1p(excess.square())
        - 0.25 * torch.log1p(lateral)
    )
    return reward, error


def _thread_score(
    z: torch.Tensor, turn: torch.Tensor, travel: torch.Tensor, pitch: torch.Tensor
) -> torch.Tensor:
    """Measure the free body's rotation inside the thread and pitch lag."""
    turns = turn / (2 * pi)
    depth = (travel - z) / pitch
    mismatch = depth - turns

    def smooth_abs(x: torch.Tensor) -> torch.Tensor:
        return (x.square() + 0.0025).sqrt()

    return (
        6 * (1 - smooth_abs(1 - turns))
        - 3 * smooth_abs(mismatch)
        - 4 * torch.relu(depth - 1).square()
        + 2 * torch.exp(-30 * (turns - 1).square() - 24 * mismatch.square())
    )


def _retention_score(
    z: torch.Tensor,
    angle: torch.Tensor,
    dz: torch.Tensor,
    turn: torch.Tensor,
    axial_gap: torch.Tensor,
    drive_z: torch.Tensor,
    drive_angle: torch.Tensor,
    centered: torch.Tensor,
    phase: torch.Tensor,
) -> torch.Tensor:
    """Score the current seat and short-term drift in units of test tolerances.

    The late weight makes losing a good seat expensive even after early
    progress. Charge continued servo travel in both directions, including
    when compliance initially hides the motion from the workpiece.
    """

    def margin(h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(5 * (1 - (h / 0.00035).square())) * torch.sigmoid(
            5 * (1 - (a / (0.2 * pi)).square())
        )

    seated = centered * margin(z, angle)
    forecast = margin(z + 32 * dz, angle + 32 * turn)
    # A tiny persistent drive can still cross the boundary over the hold.
    # Only charge travel away from the center, leaving corrections available.
    axial = (z / 0.00035 * (150 * drive_z / 0.00035)).relu()
    rotary = (angle / (0.2 * pi) * (150 * drive_angle / (0.2 * pi))).relu()
    strain = torch.log1p((axial_gap / 0.00085).square())
    late = phase.pow(6)
    risk = torch.log1p(axial + rotary)
    return (
        (6 + 36 * late) * seated * (0.6 + 0.4 * forecast)
        - (2 + 6 * late) * centered * margin(z / 2, angle / 2) * risk
        - 1.5 * strain
    )


def insertion_score(
    *,
    move: torch.Tensor,
    z: torch.Tensor,
    old_z: torch.Tensor,
    turn: torch.Tensor,
    rotation: torch.Tensor,
    travel: torch.Tensor,
    pitch: torch.Tensor,
    lateral: torch.Tensor,
    tilt: torch.Tensor,
    force: torch.Tensor,
    held: torch.Tensor,
    depths: torch.Tensor,
    peak: torch.Tensor,
    command: torch.Tensor,
    drive: torch.Tensor,
    phase: torch.Tensor,
    nist: bool,
) -> torch.Tensor:
    """Evaluate the straight insertion and one-turn scores on the actual carrier."""
    thread = pitch > 0
    normalized = force / (force + 1)
    support = normalized[:, 0] * normalized[:, 1]
    centered = torch.exp(
        -0.5 * ((lateral / 0.00065).square() + (tilt / 0.045).square())
    )
    advance = old_z.abs() - z.abs()
    soft = torch.nn.functional.softplus((depths - 0.00054) / 0.00009)
    violation = 6 * torch.tanh(soft / 3).square().mean(0)
    if nist:
        violation = violation + 6 * torch.nn.functional.softplus(
            (depths.amax(0) - 0.00060) / 0.00008
        )

    # Give inactive straight rows a finite denominator, even during backward.
    progress_score = _thread_score(
        z, rotation, travel, torch.where(thread, pitch, travel)
    )
    dz = z - old_z
    rot_err = rotation - 2 * pi
    forecast_z = z + 8 * dz
    forecast_turn = rot_err + 8 * turn

    def margin(zerr: torch.Tensor, angle_err: torch.Tensor) -> torch.Tensor:
        return centered * torch.exp(
            -0.5 * ((zerr / 0.00032).square() + (angle_err / 0.49).square())
        )

    steady = torch.exp(-0.5 * ((dz / 0.000009).square() + (turn / 0.016).square()))
    synchronization = (dz + turn * pitch / (2 * pi)) / 0.000020
    lag_cost = torch.tanh(synchronization).square() * torch.sigmoid(
        (travel - z) / 0.00015
    )
    overshoot = (-z / 0.00035).relu().square() + (rot_err / 0.56).relu().square()
    close = margin(z, rot_err)
    reward = (
        1.5 * centered
        + 0.65 * support
        + progress_score
        + 1.8 * torch.tanh(advance * 2000)
        + close * (4 + 6 * steady)
        + 3 * margin(forecast_z, forecast_turn)
        - 0.8 * lag_cost
        - 3 * torch.log1p(overshoot)
        - violation
        - 2 * (peak >= 0.0008).float()
    )
    reward = reward + _retention_score(
        z,
        rot_err,
        dz,
        turn,
        command[:, 0] - z,
        drive[:, 0],
        drive[:, 1],
        centered,
        phase,
    )
    if not nist:
        return reward

    # The eight straight parts share the actuator, but use absolute yaw.
    orientation = torch.atan2(rotation.sin(), rotation.cos()).abs() / torch.where(
        thread, 0.10, 0.05
    )
    distance = z.abs() / torch.where(thread, 0.00035, 0.0008)
    at_goal = centered * torch.exp(-0.5 * (distance.square() + orientation.square()))
    speed = move.norm(dim=1) / 0.00016
    still = torch.exp(-speed.square() - (turn / 0.009).square())
    progress = 6 * (1 - z.abs() / travel) - 1.5 * torch.tanh(orientation).square()
    straight = (
        1.5 * centered
        + support
        * (
            1
            + progress
            + 2 * torch.tanh(advance * 2000)
            + at_goal * (4 + 3 * still)
            + 0.25 * held.clamp(max=8)
        )
        - violation
        - 2 * (peak >= 0.0008).float()
    )
    return torch.where(thread, reward, straight)


def _spindle_cost(request: torch.Tensor) -> torch.Tensor:
    """Penalize cumulative windup before clamping at either command stop."""
    low = torch.nn.functional.softplus((-0.18 - request) / 0.04)
    high = torch.nn.functional.softplus((request - 7.73) / 0.04)
    return 0.01 * (low + high)


# Common, signed travel per unit action at 15 Hz, independent of thread state.
# 443 samples allow 7.09 mm and 10.63 rad, exceeding the furthest reset's
# 4 mm axial excursion and the single-turn target, before travel stops.
AXIAL_STEP = 0.000016
SPIN_STEP = 0.024


def _approach_cost(
    forecast: torch.Tensor,
    height: torch.Tensor,
    travel: torch.Tensor,
    pitch: torch.Tensor,
    turn: torch.Tensor,
    spindle: torch.Tensor,
    feed: torch.Tensor,
) -> torch.Tensor:
    """Price predicted overrun and excess pitch lead in both controller arms.

    Use measured motion for braking. Also check the unmodified axial request
    over eight samples at the common reference rate so a controller reversal
    cannot conceal continued pressure. No term sets the actuator command.
    """

    def excess(distance: torch.Tensor, scale: float) -> torch.Tensor:
        return torch.hypot(torch.ones_like(distance), distance.relu() / scale) - 1

    # Leave 20 um deadband around the overlap centre for static holding.
    brake = excess(-forecast - 0.000020, 0.000080)
    pressure = excess(8 * AXIAL_STEP * feed - height - 0.000350, 0.000100)
    # Before entry, spinning the spindle without advancing the thread changes
    # the phase at engagement. Once engaged, one turn advances one pitch.
    # Allow seating clearance to grow towards the final turn.
    free = torch.sigmoid((height - travel - 0.0001) / 0.000040)
    free_spin = excess((spindle - turn).abs() - 0.45, 0.35)
    lead = travel - height - pitch * (turn / (2 * pi))
    clearance = 0.00018 + 0.00022 * torch.sigmoid((turn - 5) / 0.3)
    mismatch = excess(lead.abs() - clearance, 0.000180)
    return 0.12 * brake + 0.05 * pressure + 0.04 * torch.lerp(mismatch, free_spin, free)


def deadline_score(
    *,
    step: torch.Tensor,
    state: torch.Tensor,
    valid: torch.Tensor,
    base: torch.Tensor,
    yaw: torch.Tensor,
    pitch: torch.Tensor,
    height: torch.Tensor,
    turn: torch.Tensor,
    drift: torch.Tensor,
    lateral: torch.Tensor,
    spindle: torch.Tensor,
    travel: torch.Tensor,
    feed: torch.Tensor,
    request: torch.Tensor,
    tracking: torch.Tensor,
    load: torch.Tensor,
    limit: torch.Tensor,
    depth: torch.Tensor,
    peak: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FORGE C0 score with bounded post-deadline credit and a 25 µm transition."""
    error = 0.5 * (height + 0.00035 - (0.375 * pitch - base[:, 2]))
    previous, eligibility = state.unbind(1)
    radial = base[:, :2].norm(dim=1)
    upper = 0.375 * pitch - base[:, 2]
    width = 25.0 * 1e-6
    gate = (
        torch.sigmoid(upper / width)
        * torch.sigmoid((0.0025 - radial) / 0.00015)
        * torch.sigmoid(-yaw.sin() / 0.06)
    )
    forecast = error + 0.00015 * torch.tanh(drift * 8 / 0.00015)
    aligned = 1 / (1 + lateral + ((turn - 2 * pi) / (0.2 * pi)).square())

    def seat(distance: torch.Tensor) -> torch.Tensor:
        return 1 / (1 + (distance / 0.000060).square())

    rotation = 1 - ((turn / (2 * pi) - 1).square() + 0.0025).sqrt()
    depth_cost = torch.log1p((error / 0.0006).square())
    phase = ((step - 320) / 130).clamp(0, 1)
    ramp = phase.square() * (3 - 2 * phase)
    # Spindle angle remains meaningful in free space before thread entry.
    shaft = 1 - ((spindle / (2 * pi) - 1.04).square() + 0.0025).sqrt()
    lower = 2 * error + upper
    gate = gate * torch.sigmoid(lower / width)
    center = torch.log1p(lateral)
    phase_score = shaft + 0.15 * rotation - 0.12 * depth_cost - 0.05 * center
    stable = aligned * (0.5 * seat(error) + 0.5 * seat(forecast))
    value = phase_score + 0.25 * stable + 0.20 * ramp * gate
    passed = valid.float()
    handover = ((step >= 443) & (step <= 450)) * (0.65 * gate + 0.35 * stable) / 8
    milestones = 0.75 * (step == 449) + 0.25 * (step == 450)
    progress = value - previous + handover + milestones * passed
    eligibility = torch.where(step == 449, 0.5 * (gate + passed), eligibility)
    hold = eligibility * stable * (0.25 / 150)
    deadline = 64 * torch.where(step <= 450, progress, hold)
    measured = 0.001 * tracking + 0.05 * (load - limit).relu()
    risk = torch.nn.functional.softplus((depth - 0.0006) / 0.00005)
    cost = measured + 0.05 * risk + 0.06 * (peak >= 0.0008)
    cost = cost + _spindle_cost(request)
    cost = cost + _approach_cost(forecast, height, travel, pitch, turn, spindle, feed)
    return deadline - cost, torch.stack((value, eligibility), dim=1)
