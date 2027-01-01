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

"""C0 servo and force-aware seating objectives for the FORGE gear benchmark."""

from __future__ import annotations

import torch

__all__ = []


def _load_cost(peak: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
    """Charge a transient impact even if the final substep is unloaded."""
    # Reserve headroom below the per-episode limit. Log growth bounds the
    # derivative of the penalty on exceptionally large contact impulses.
    excess = torch.nn.functional.softplus(8 * (peak / limit - 0.75)) / 8
    return 12 * torch.log1p((2 * excess).square())


def _travel_increment(
    position: torch.Tensor, step: torch.Tensor, low: float, high: float, band: float
) -> torch.Tensor:
    """Reduce only motion toward the active stop. Keep the actual forward Jacobian.

    The band must be at least twice the largest step. Inside the band the
    denominator is at least half the band, so the update cannot cross the stop.
    No unconstrained command accumulates behind a clipped physical target.
    """
    gap = torch.where(step < 0, position - low, high - position).clamp_min(0)
    reserve = band * (1 - gap / band).relu().square()
    return (position + step * (gap / (gap + reserve))).clamp(low, high)


def _braking_cost(
    height: torch.Tensor,
    descent: torch.Tensor,
    target: torch.Tensor,
    request: torch.Tensor,
) -> torch.Tensor:
    """Charge imminent axial impact and continued demand against a stop.

    Inputs are workpiece height, measured descent per 10 ms, the applied
    axial target (all in metres), and the signed normalized drive request.
    The lookahead spans the observed servo lag. There is no step schedule.
    """
    closing = (descent / 0.00020).relu()
    risk = torch.sigmoid((7 * descent.relu() + 0.00025 - height) / 0.00032)
    push = request.relu().square()
    preload = torch.sigmoid((-target - 0.00018) / 0.00016)
    return risk * (2.0 * closing.square() + 3.0 * push) + preload * (2.0 + 3.0 * push)


def _approach_cost(command: torch.Tensor, request: torch.Tensor) -> torch.Tensor:
    """Estimate excess travel if positive demand persists through 20 ms of lag.

    The measured servo delay spans two control steps. Extrapolation uses
    commanded stroke as an upper bound. It never changes the physical input
    and never requires a particular action, contact time or finger pose.
    """
    pending = 2.0 * 0.00020 * request.relu()
    # A linear tail keeps the gradient finite during severe overshoots.
    return 0.50 * torch.nn.functional.softplus((pending - command) / 0.00012)


def _drift_cost(
    height: torch.Tensor, change: torch.Tensor, request: torch.Tensor
) -> torch.Tensor:
    """Charge outward drive and measured retreat without restricting corrections."""
    side = (height / 0.00004).clamp(-1, 1)
    away = (-side * request).relu()
    drift = (side * change).relu()
    return 0.65 * torch.log1p((away / 0.035).square()) + 0.35 * torch.log1p(
        (drift / 0.000008).square()
    )


def _blend(step: torch.Tensor, start: float, end: float) -> torch.Tensor:
    x = ((step - start) / (end - start)).clamp(0, 1)
    return x.square() * (3 - 2 * x)


def _seat_distance(height: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    """Penalize a residual free fall even where the force Jacobian vanishes.

    Keep a small clearance band early in the hold. Close it before the
    final load window and discourage early compression. This cost uses the
    measured free body and never supplies an actuator target.
    """
    remaining = 1 - _blend(step, 190, 238)
    excess = (height - 0.000055 * remaining).relu()
    # A smooth upper bound keeps large initial errors from dominating.
    gap = 0.0006 * torch.tanh(excess / 0.0006)
    early = (0.000020 - height).relu()
    return 1.15 * torch.log1p((gap / 0.000100).square()) + (
        0.16 * remaining * torch.log1p((early / 0.000020).square())
    )


def _seat_load(load: torch.Tensor, step: torch.Tensor, dt: float) -> torch.Tensor:
    """Use a brief, continuous support interval while still charging all impulse.

    A single pulse and steady support can have the same mean. Score every
    millisecond against a light preload.
    """
    ramp = _blend(step, 242, 246)
    impulse = 50.0 * load.sum(0) * dt
    duration = 4.0 * (load / (0.1 + load)).sum(0) * dt
    peak = 0.65 * torch.log1p(load.amax(0).square())
    support = torch.log1p(((load - 0.080) / 0.065).square()).mean(0)
    return impulse + peak + (1 - ramp) * duration + 0.55 * ramp * support


def _feedback_load(load: torch.Tensor, clock: torch.Tensor) -> torch.Tensor:
    """Reduce low-force feedback near handover while retaining overload sensitivity.

    Both ramps have zero slope at their endpoints. The sensor stays connected
    to the policy graph. Contact dynamics and scoring always use raw newtons.
    """
    late = _blend(clock, 220, 234)
    normal = _blend(load, 0.10, 0.30)
    return load * (1.0 - 0.75 * late * (1.0 - normal))


def _handover_load(force: torch.Tensor) -> torch.Tensor:
    """Prefer brief partial support near 25 percent of the free carrier weight."""
    target = 0.25 * 0.060 * 9.81
    return torch.log1p(((force - target) / 0.12).square())


def _transfer_impact(
    load: torch.Tensor,
    fz: torch.Tensor,
    height: torch.Tensor,
    vz: torch.Tensor,
) -> torch.Tensor:
    """Score a 100 ms release at a fixed physical time scale.

    Average across 10 ms intervals before measuring steady motion. This
    limits sensitivity to alternating velocity noise. Penalize transient
    loading by both excess impulse and a short time average of the force.
    The separate evaluator still checks every unsmoothed 1 ms sample.
    """
    weight = 0.060 * 9.81
    # Apply nonlinearities at the real physics cadence. In particular a
    # short overload must not disappear by averaging before rectification.
    dose = (load - 1.5 * weight).relu()
    block = load.shape[0] // 10
    dt = 0.10 / load.shape[0]
    first = slice(0, 3 * block)
    last = slice(-3 * block, None)
    gap = (height.relu().square() + 0.00002**2).sqrt() - 0.00002
    fall = (gap + (-vz).relu().square() / (2 * 9.81))[first]
    energy = torch.log1p(fall.mean(0) / 0.00005)
    # Support is measured during opening, before the fingers separate.
    blocks = fz.unflatten(0, (10, block)).mean(1)
    handover = _handover_load(blocks[:3]).mean(0)
    excess = dose.sum(0) * dt
    width = block // 2
    envelope = load.unfold(0, width, 1).mean(-1).amax(0)
    shock = torch.log1p((envelope / weight).square()) + torch.log1p(excess / 0.002)
    support = torch.log1p((blocks[-3:] / weight - 1).square()).mean(0)
    v = vz[last].unflatten(0, (3, block)).mean(1)
    # Include a dead band for harmless substep motion while retaining a
    # penalty for oscillations that a block average alone could hide.
    vibration = (vz[last].abs() - 0.002).relu().square().mean(0)
    rest = torch.log1p(
        (height[last] / 0.0001).square().mean(0)
        + (v.square().mean(0) + vibration) / 0.005**2
    )
    return 6.0 * energy + 1.5 * handover + 0.10 * shock + 2.0 * support + rest


def _insertion_reward(
    offset: torch.Tensor,
    motion: torch.Tensor,
    travel: torch.Tensor,
    delta_angle: torch.Tensor,
    angle: torch.Tensor,
    tilt: torch.Tensor,
    force: torch.Tensor,
    action: torch.Tensor,
    previous: torch.Tensor,
    command: torch.Tensor,
    held: torch.Tensor,
    step: torch.Tensor,
    load: torch.Tensor,
    limit: torch.Tensor,
    depth: torch.Tensor,
    peak_depth: torch.Tensor,
) -> torch.Tensor:
    """Measure feed and seating from the carrier, with all ten raw CAD samples."""
    height = offset[:, 2]
    dz = motion[:, 2]
    axial = height.abs()
    lateral = offset[:, :2].norm(dim=1)
    # Saturate each pad contribution beyond 5 N. Keep the product explicit
    # so the backward pass does not synchronize during graph capture.
    t = ((force - 2.0) / 3.0).clamp(0, 1)
    bridge = 2.0 / 3.0 + t * (1.0 / 3.0 - t * (1.0 / 24.0 + t / 12.0))
    pad = torch.where(force <= 2.0, force / (force + 1.0), bridge)
    support = pad[:, 0] * pad[:, 1]
    orientation = angle / 0.05
    centered = torch.exp(
        -0.5 * ((lateral / 0.00065).square() + (tilt / 0.045).square())
    )
    at_goal = centered * torch.exp(
        -0.5 * ((axial / 0.0008).square() + orientation.square())
    )
    speed = motion.norm(dim=1) / 0.00016
    still = torch.exp(-speed.square() - (delta_angle / 0.009).square())
    advance = (height - dz).abs() - axial
    progress = 6 * (1 - axial / travel) - 1.5 * torch.tanh(orientation).square()
    margin = torch.nn.functional.softplus((depth - 0.00054) / 0.00009)
    violation = 6 * torch.tanh(margin / 3).square().mean(0)
    violation = violation + 6 * torch.nn.functional.softplus(
        (depth.amax(0) - 0.00060) / 0.00008
    )
    reward = (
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
        - 2 * (peak_depth >= 0.0008).float()
    )
    reward = reward - (_load_cost(load.amax(0), limit) + _seat_load(load, step, 0.001))
    reward = (
        reward
        - 0.035 * (action - previous).square().sum(1)
        - 0.003 * action.square().sum(1)
    )
    request = action[:, 2]
    feed = _braking_cost(height, -dz, command, request) + _approach_cost(
        command, request
    )
    forecast = height + 0.00015 * torch.tanh(dz / 0.000015)
    hold = (
        _drift_cost(height, dz, request)
        + _seat_distance(height, step)
        + 0.5 * _seat_distance(forecast, step + 10)
    )
    return reward - torch.lerp(feed, hold, _blend(step, 130, 160))
