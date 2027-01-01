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

"""Configuration for dexterous contact search without a simulation scene."""

from __future__ import annotations

from dataclasses import MISSING

import numpy as np

from embodichain.utils import configclass

__all__ = [
    "DexterousFingerCfg",
    "DexterousPreshapeCfg",
    "DexterousHandCfg",
    "DexterousGraspPoseGeneratorCfg",
]

_IDENTITY = tuple(tuple(row) for row in np.eye(4).tolist())


@configclass
class DexterousFingerCfg:
    """One independently stopping closing group with a designated contact link.

    All moving collision links of this group must be included in ``links``.
    To restrict contact to part of the tip, set an axis and lower projection
    in the tip frame, and optionally a minimum alignment with its pad normal.
    """

    joints: tuple[str, ...] = MISSING
    links: tuple[str, ...] = MISSING
    tip: str = MISSING
    travel: float = 1.0
    """Maximum multiplier applied to the named closing direction."""
    preload_scale: float = 1.0
    """Scale applied to the preload fraction of this group's full travel."""
    tip_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    min_projection_m: float | None = None
    pad_normal: tuple[float, float, float] | None = None
    min_pad_cosine: float = 0.5


@configclass
class DexterousPreshapeCfg:
    """Named independent-joint start positions and signed relative motion.

    For explicit postures both mappings cover every active joint. Zero direction holds a joint
    fixed. Optional symmetric jitter moves both start and end by the same
    amount. All positions use native SI joint units (radians or metres).
    """

    pregrasp_qpos: dict[str, float] = MISSING
    closing_direction: dict[str, float] = MISSING
    jitter: dict[str, float] = {}
    offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Shift the expected pair midpoint in palm coordinates for this preshape."""
    rotation_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Add to the hand's XYZ rotation bounds before applying the YXZ rotation."""
    sample_joint: str | None = None
    """Sweep this non-closing coordinate over its coupled URDF limits.
    In this mode pregrasp_qpos gives only the other fixed joint values.
    Moving joints start at their open limit, opposite the closing direction.
    """
    sample_count: int = 8
    """Maximum collision-free joint values retained per sweep."""


@configclass
class DexterousHandCfg:
    """Explicit hand calibration and pregrasp templates.

    Contact frame X spans the opposing surfaces, Z points into the grasp.
    The origin is the expected antipodal midpoint expressed in the palm.
    Rotation and translation perturbations are expressed in palm axes.
    """

    palm_link: str = MISSING
    joint_names: tuple[str, ...] = MISSING
    fingers: tuple[DexterousFingerCfg, ...] = MISSING
    preshapes: tuple[DexterousPreshapeCfg, ...] = MISSING
    palm_from_contact_frame: tuple[tuple[float, ...], ...] = _IDENTITY
    palm_from_tcp: tuple[tuple[float, ...], ...] = _IDENTITY
    min_span_m: float = 0.001
    max_span_m: float = 0.15
    offset_jitter_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_min_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_max_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Bounds in X, Y, Z order, applied about fixed axes in Y, X, Z order."""
    ignored_pairs: tuple[tuple[str, int, str, int], ...] = ()
    """Assembly exceptions (link, hull index, link, hull index) for self checks."""
    additional_contacts: tuple[str, ...] = ()
    """Extra links eligible for simultaneous contact, e.g. the palm."""
    contact_groups: tuple[tuple[str, ...], ...] = ()
    """Link groups for physical validation, independent of fingertip regions."""
    required_tip_groups: tuple[tuple[str, ...], ...] = ()
    """Require one geometric contact per group of tips. Empty requires all tips."""


@configclass
class DexterousGraspPoseGeneratorCfg:
    """Sampling, geometric acceptance and deduplication of hand postures."""

    sample_count: int = 1024
    proposal_count: int = 96
    """Number of base pair and preshape draws before approach expansion."""
    max_candidates: int = 50
    seed: int = 0
    ray_deviation_angle: float = 0.08
    approach_tolerance_deg: float = 45.0
    side_axis: tuple[float, float, float] | None = None
    """Optional object-local axis about which to sample side approaches."""
    center_radius_m: float | None = None
    """Optional maximum distance from pair midpoint to mesh bounds center."""
    approach_distance_m: float = 0.0
    """Positive values also check the straight approach to the pregrasp."""
    support_plane: tuple[float, float, float, float] | None = None
    """Optional world plane (nx, ny, nz, d). Free space has n dot x + d > 0."""
    hull_count: int = 4
    contact_tolerance_m: float = 1e-6
    self_steps: int = 33
    nms_distance_m: float = 0.003
    nms_angle_rad: float = 0.08
    nms_joint_tolerance: float = 0.02
    include_top_down: bool = False
    """Share the proposal budget between side approaches and negative side_axis."""
    approach_direction_samples: int = 1
    """Number of rolls around each sampled pair for each requested approach."""
    approach_deviation_angle: float = np.pi / 6
    """Half-width of the roll interval in radians. One sample uses zero roll."""

    pregrasp_clearance_m: float = 0.0
    """Minimum object clearance of the open hand up to the start of closure."""

    def __post_init__(self) -> None:
        for name in (
            "sample_count",
            "proposal_count",
            "approach_direction_samples",
            "max_candidates",
            "hull_count",
            "self_steps",
            "seed",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < {
                "seed": 0,
                "self_steps": 2,
            }.get(name, 1):
                raise ValueError(f"Invalid {name}: {value}")
        for name in (
            "approach_distance_m",
            "pregrasp_clearance_m",
            "nms_distance_m",
            "nms_angle_rad",
            "nms_joint_tolerance",
            "approach_tolerance_deg",
            "approach_deviation_angle",
            "ray_deviation_angle",
            "contact_tolerance_m",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Expected finite nonnegative {name}")
        if self.include_top_down and self.side_axis is None:
            raise ValueError("include_top_down requires side_axis")
        if (
            self.approach_tolerance_deg > 180
            or self.approach_deviation_angle > np.pi
            or self.ray_deviation_angle > np.pi
            or self.nms_angle_rad > np.pi
        ):
            raise ValueError("Angular tolerance exceeds a half turn")
        if self.contact_tolerance_m < 1e-8:
            raise ValueError("Require contact_tolerance_m >= 1e-8 m")
        if self.center_radius_m is not None and not (0 < self.center_radius_m < np.inf):
            raise ValueError("center_radius_m must be finite and positive")
        for key, size in (("side_axis", 3), ("support_plane", 4)):
            v = getattr(self, key)
            if v is not None and (
                np.shape(v) != (size,)
                or not np.isfinite(v).all()
                or np.linalg.norm(v[:3]) < 1.0e-10
            ):
                raise ValueError(f"Invalid {key}")
