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

"""Resolve physical deployment options independently of Gym or learning sessions."""

from __future__ import annotations

from enum import Enum
from typing import Any

from embodichain.data_pipeline.datasets.motion_sampling import MotionStartSamplerCfg
from embodichain.extensions.robots._motion import TrackingProfile, load_tracking_profile
from embodichain.utils import configclass
from ._task import MotionTrackingCfg

__all__: list[str] = []


class StateLayout(str, Enum):
    """Physical storage conventions understood by the tracking task."""

    SCENE = "scene"
    PACKED = "packed"


@configclass
class TrackingOptions:
    """Motion source, controls and reset settings for both state layouts."""

    state_layout: str = "scene"
    motion_path: str = ""
    quaternion_order: str = "xyzw"
    reference_displacement: bool = True
    clips: list[str] | None = None
    observation_noise: bool = True
    random_start: bool = True
    fixed_clip_assignment: bool = False
    adaptive_sampling: bool = False
    sampler: MotionStartSamplerCfg = MotionStartSamplerCfg()
    reset_noise: bool = False
    domain_randomization: bool = False
    randomize_com_once: bool = False
    reference_orientation_history: bool = False
    full_reference_residual: bool = False
    xy_feedback: bool = False
    compile_mode: str | None = None
    gamma: float = 0.99
    task: MotionTrackingCfg = MotionTrackingCfg()

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> TrackingOptions:
        """Accept the shared Gym switches alongside the existing nested task."""
        options = options.copy()
        layout = StateLayout(options.get("state_layout", "scene"))
        if layout is StateLayout.PACKED:
            options.setdefault("adaptive_sampling", True)
            options.setdefault("reset_noise", True)
            if options.get("quaternion_order", "xyzw") != "xyzw":
                raise ValueError("Packed motions require XYZW quaternions")
            unsupported = options.keys() & {
                "domain_randomization",
                "randomize_com_once",
                "compile_mode",
                "random_start",
                "fixed_clip_assignment",
                "sampler",
            }
            if unsupported:
                raise ValueError(f"Unsupported packed options: {sorted(unsupported)}")
        options.pop("profile", None)
        task = options.pop("task", {})
        settings = task.to_dict() if isinstance(task, MotionTrackingCfg) else dict(task)
        for key in ("future_offsets", "align_body_velocity_heading"):
            if key in options:
                settings[key] = options.pop(key)
        result = cls(**options, task=MotionTrackingCfg(**settings))
        if isinstance(result.sampler, dict):
            result.sampler = MotionStartSamplerCfg(**result.sampler)
        result.validate()
        if not 0 < result.gamma < 1:
            raise ValueError("Tracking discount must lie in (0, 1).")
        return result


def resolve_options(options: dict) -> tuple[TrackingProfile, TrackingOptions]:
    """Resolve the profile and archive identically for simulation and clip discovery."""
    options = options.copy()
    key = options.pop("profile", None)
    if "state_layout" not in options or not key:
        raise ValueError(
            "Motion tracking requires a state_layout and vendor/model profile"
        )
    profile = load_tracking_profile(key)
    options.setdefault("motion_path", profile.motion_path)
    if not options["motion_path"]:
        raise ValueError("A reference motion archive is required")
    return profile, TrackingOptions.from_options(options)


def deployment_options(gym: dict) -> dict:
    """Require the registered task and an explicit physical deployment."""
    if gym["id"] != "MotionTrackingRL-v1":
        raise ValueError(f"Expected a motion tracking deployment, got {gym['id']!r}")
    options = gym["env"]["extensions"]["motion_tracking"]
    if options.get("state_layout") not in tuple(StateLayout) or not options.get(
        "profile"
    ):
        raise ValueError("Motion tracking requires a state_layout and profile")
    return options
