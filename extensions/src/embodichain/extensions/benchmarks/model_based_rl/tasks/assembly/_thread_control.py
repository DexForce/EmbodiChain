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

"""Independent disturbance schedules and spindle commands for the insertion arm."""

from __future__ import annotations

from math import pi

import torch

from ._thread_objective import AXIAL_STEP, SPIN_STEP

__all__ = ["pulse", "schedule", "spindle_command"]


def schedule(
    count: int, seed: int, episode: int, device: torch.device, condition: str
) -> torch.Tensor:
    """Draw disturbances independently of initial poses and policy samples."""
    rng = torch.Generator(device=device).manual_seed(11_000_000 + seed * 1009 + episode)
    u = torch.rand((count, 5), generator=rng, device=device)
    if condition == "mixed":
        order = torch.randperm(count, device=device, generator=rng)
        mode = torch.where(order < count // 2, 0, 1 + order % 3)
    else:
        mode = torch.full(
            (count,),
            ("plain", "entry", "axial", "twist").index(condition),
            device=device,
        )
    onset = torch.where(
        u[:, 0] < 0.5, 120 + (81 * u[:, 1]).floor(), 300 + (91 * u[:, 1]).floor()
    )
    direction = torch.where(u[:, 2] < 0.5, -1.0, 1.0)
    amplitude = torch.where(u[:, 3] < 0.5, 0.5, 1.0)
    return torch.stack((mode, onset, direction, amplitude, u[:, 4]), 1)


def pulse(
    plan: torch.Tensor, clock: torch.Tensor, timed: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply an 80 ms pulse, with a fractional last interval for 15 Hz control."""
    mode, onset, direction, amplitude, _ = plan.unbind(1)
    age = clock + 1 - onset
    active = ((age >= 0) & (age < 8)) * amplitude * 2
    normal = active * (mode == 2) * direction * 1.5
    torque = active * (mode == 3) * 0.018
    zero = torch.zeros_like(normal)
    wrench = torch.stack((zero, zero, normal, zero, zero, torque), 1)
    remaining = 0.08 * 1005 - 67 * age if timed else zero
    return wrench, remaining


def _seating_rates(
    height: torch.Tensor, rotation: torch.Tensor, axial_rate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    axial = torch.sigmoid((height - 0.00010) / 0.000045)
    angular = torch.sigmoid((2 * pi - rotation - 0.68) / 0.115)
    return 0.00000024 + (axial_rate - 0.00000024) * axial, 0.00030 + 0.04470 * angular


def spindle_command(
    action: torch.Tensor,
    command: torch.Tensor,
    height: torch.Tensor,
    spindle: torch.Tensor,
    rotation: torch.Tensor,
    travel: torch.Tensor,
    pitch: torch.Tensor,
    *,
    nist: bool,
    timed: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate incremental commands and preserve requests before saturation."""
    z, angle = command.unbind(1)
    feed, spin = action[:, 2:4].unbind(1)
    if timed:
        dz, da = AXIAL_STEP * feed, SPIN_STEP * spin
    elif nist:
        # Straight pegs brake at the mouth and seat. Four threads share the
        # spindle, with a different feed scale for each pitch.
        entry = torch.sigmoid((travel - z - 0.0022) / 0.0004)
        stroke = torch.sigmoid((z - 0.0026) / 0.0005)
        direct = 0.000003 + stroke * (0.00008 - 0.000003 + (0.00024 - 0.00008) * entry)
        scale = torch.where(pitch > 0, pitch / 0.002, 1.0)
        approach = 0.0000015 + 0.0000145 * torch.tanh(z / (0.00045 * scale)).square()
        free = torch.sigmoid((z - travel - 0.00018) / 0.00007)
        axial, rotary = _seating_rates(
            height, rotation, scale * approach + 0.000044 * free
        )
        dz = torch.where(pitch > 0, axial, direct) * feed
        da = torch.where(pitch > 0, rotary, 0.002) * spin
    else:
        # Reduce free-space spindle lead before thread entry.
        free = torch.sigmoid((height - travel - 0.0001) / 0.000025)
        lead_deg = (spindle - rotation).abs() * 180 / pi
        gain = 1 - 0.95 * torch.sigmoid((lead_deg - 40) / 3) * free
        entry = torch.sigmoid((z - travel - 0.00018) / 0.00007)
        rate = (
            0.0000015 + 0.0000145 * torch.tanh(z / 0.00045).square() + 0.000044 * entry
        )
        axial, rotary = _seating_rates(height, rotation, rate)
        dz, da = axial * feed, rotary * (spin * gain)
    z = (z - dz).clamp(-0.001 if nist else -0.0006, 0.077)
    angle = angle + da
    next_angle = torch.where(
        pitch > 0, angle.clamp(-0.25, 7.8), angle.clamp(-0.14, 0.14)
    )
    return torch.stack((z, next_angle), 1), torch.stack((-dz, da), 1)
