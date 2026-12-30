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

from embodichain.data_pipeline.datasets.motion_sampling import MotionStartSamplerCfg
from embodichain.extensions.robots._motion import TrackingProfile, load_tracking_profile
from embodichain.utils import configclass
from ._task import MotionTrackingCfg

__all__: list[str] = []


@configclass
class TrackingOptions:
    """Motion source, controls and reset settings for the physical environment."""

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

    def __post_init__(self) -> None:
        if isinstance(self.task, dict):
            self.task = MotionTrackingCfg(**self.task)
        if isinstance(self.sampler, dict):
            self.sampler = MotionStartSamplerCfg(**self.sampler)
        if not 0 < self.gamma < 1:
            raise ValueError("Tracking discount must lie in (0, 1).")


def resolve_options(options: dict) -> tuple[TrackingProfile, TrackingOptions]:
    """Resolve the profile and archive identically for simulation and clip discovery."""
    options = options.copy()
    key = options.pop("profile", None)
    if not key:
        raise ValueError("Motion tracking requires a vendor/model profile")
    profile = load_tracking_profile(key)
    options.setdefault("motion_path", profile.motion_path)
    if not options["motion_path"]:
        raise ValueError("A reference motion archive is required")
    settings = TrackingOptions(**options)
    settings.validate()
    return profile, settings


def deployment_options(gym: dict) -> dict:
    """Require the registered task and an explicit physical deployment."""
    if gym["id"] != "MotionTrackingRL-v1":
        raise ValueError(f"Expected a motion tracking deployment, got {gym['id']!r}")
    options = gym["env"]["extensions"]["motion_tracking"]
    if not options.get("profile"):
        raise ValueError("Motion tracking requires a vendor/model profile")
    return options
