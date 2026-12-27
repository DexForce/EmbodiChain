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

"""Calibration, landmarks and results exchanged with a humanoid motion solver."""

from __future__ import annotations
from dataclasses import MISSING
import math
from pathlib import Path
from typing import NamedTuple
import numpy as np
import torch
from embodichain.utils import configclass

__all__ = ["RetargetRig", "Feet", "LandmarkMotion", "FittedClip"]

SIDES = ("left", "right")
FRAMES = (
    "pelvis",
    "chest",
    *(
        f"{side}_{part}"
        for side in SIDES
        for part in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist")
    ),
)
HIPS = [FRAMES.index(side + "_hip") for side in SIDES]
ANKLES = [FRAMES.index(side + "_ankle") for side in SIDES]


@configclass
class RetargetRig:
    """Named calibration for one floating-base robot. All angles are in radians.

    The reference is the URDF zero pose. Each optional seed maps a common axis
    label to a signed joint name. Missing coordinates start at the rest posture.
    The semantically identified pelvis need not be the floating link.

    Each ``ik_weights`` entry overrides the position and rotation weights of
    one body part on both sides. ``support_radius`` bounds the horizontal
    stance correction in meters relative to the hip midpoint.
    ``leg_adjustment`` bounds the vertical stance-leg shortening in meters.
    Set both ``foot_gap`` (meters) and ``max_abduction``
    (radians) to enable lateral clearance proposals with signed hip rolls.
    """

    asset: Path = MISSING
    joints: tuple[str, ...] = MISSING
    rest: tuple[float, ...] = MISSING
    root: str = MISSING
    frames: dict[str, str] = MISSING
    seeds: dict[str, str] = {}
    rates: tuple[float, ...] = ()
    speed_limit: float | None = None
    capsule_length: str = "segment"
    ik_weights: dict[str, tuple[float, float]] = {}
    support_radius: float = 0.008
    leg_adjustment: float = 0.012
    foot_gap: float = 0.0
    max_abduction: float = 0.0

    def check(self) -> None:
        """Reject ambiguous or incomplete mappings before reading a dataset."""
        self.validate()
        if set(self.frames) != set(FRAMES) or len(set(self.frames.values())) != len(
            FRAMES
        ):
            raise ValueError(
                "Expected distinct links for all bilateral semantic frames"
            )
        if self.root not in (self.frames["pelvis"], self.frames["chest"]):
            raise ValueError("Floating link must represent pelvis or chest")
        names = [v.removeprefix("-") for v in self.seeds.values()]
        if len(set(names)) != len(names) or not set(names) <= set(self.joints):
            raise ValueError("Joint seeds must name distinct robot joints")
        if not math.isfinite(self.support_radius) or self.support_radius <= 0:
            raise ValueError(
                "The support correction radius must be positive and finite"
            )
        parts = {name.split("_")[-1] for name in FRAMES}
        for part, pair in self.ik_weights.items():
            if (
                part not in parts
                or not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or not all(
                    isinstance(w, (int, float)) and math.isfinite(w) and w >= 0
                    for w in pair
                )
            ):
                raise ValueError(
                    "Expected position and rotation weights per semantic body part"
                )
        for value in (self.foot_gap, self.max_abduction, self.leg_adjustment):
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    "Expected finite nonnegative weights and foot constraints"
                )
        if self.foot_gap or self.max_abduction:
            if not (self.foot_gap and self.max_abduction) or not all(
                side + "_hip_roll" in self.seeds for side in SIDES
            ):
                raise ValueError(
                    "Foot separation needs a gap, an angle cap and both hip roll axes"
                )
        if self.capsule_length not in ("total", "segment"):
            raise ValueError("Invalid capsule length convention")
        if (
            not self.joints
            or len(set(self.joints)) != len(self.joints)
            or len(self.rest) != len(self.joints)
            or not all(map(math.isfinite, self.rest))
            or len(self.limits) != len(self.joints)
            or not all(math.isfinite(x) and x > 0 for x in self.limits)
        ):
            raise ValueError("Expected a rest pose and positive speed limit per joint")

    @property
    def limits(self) -> tuple[float, ...]:
        """Maximum joint rates in the declared tracking order."""
        if self.speed_limit is None:
            return self.rates
        return (
            tuple(min(x, self.speed_limit) for x in self.rates)
            if self.rates
            else (self.speed_limit,) * len(self.joints)
        )


class Feet(NamedTuple):
    """Bilateral ankle frames, lowest sole points in foot coordinates and heights."""

    position: torch.Tensor
    rotation: torch.Tensor
    local: torch.Tensor
    height: torch.Tensor

    def points(self) -> torch.Tensor:
        """World coordinates of the current contact patches."""
        return self.position + (self.rotation @ self.local[..., None]).squeeze(-1)

    def displacements(self) -> torch.Tensor:
        """Follow the same material point for one interval, including foot roll."""
        rotation = self.rotation.diff(dim=0)
        return self.position.diff(dim=0) + (
            rotation @ self.local[:-1, ..., None]
        ).squeeze(-1)


class LandmarkMotion(NamedTuple):
    """World-space landmarks with orientations relative to the reference pose."""

    positions: torch.Tensor
    rotations: torch.Tensor
    reference: torch.Tensor
    coordinates: dict[str, torch.Tensor]
    feet: Feet


class FittedClip(NamedTuple):
    """Tracking states, scalar checks and per-frame projection diagnostics."""

    """Solved XYZW states, world velocities and projection diagnostics."""

    poses: np.ndarray
    velocities: np.ndarray
    quality: dict[str, float]
    corrections: np.ndarray
