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

"""Configuration-owned motion task. Scene and packed physics share the tracking contract."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import torch
from embodichain.compute.kinematics.tree import TreeKinematics
from embodichain.data_pipeline.datasets.motion import MotionLibrary
from embodichain.extensions.robots._motion import load_tracking_profile
from embodichain.lab.gym.envs import BaseEnv, EmbodiedEnvCfg
from embodichain.lab.gym.utils.registration import get_env_spec, register_env
from ._task import MotionTrackingCfg, MotionTrackingTask

__all__ = ["MotionTrackingEnv"]


def _resolve_options(options: dict) -> tuple:
    """Resolve the profile and archive identically for simulation and clip discovery."""
    options = options.copy()
    key = options.pop("profile", None)
    if not key:
        raise ValueError("Motion tracking requires a vendor/model profile")
    profile = load_tracking_profile(key)
    options.setdefault("motion_path", profile.motion_path)
    if not options["motion_path"]:
        raise ValueError("A reference motion archive is required")
    return profile, options


def _deployment_options(gym: dict, layout: str) -> dict:
    """Check the registered task and physical state layout before allocating it."""
    env = get_env_spec(gym["id"]).cls
    if not issubclass(env, MotionTrackingEnv):
        raise ValueError(f"Expected a motion tracking deployment, got {gym['id']!r}")
    options = gym["env"]["extensions"]["motion_tracking"]
    actual = options.get("state_layout")
    if env is not MotionTrackingEnv:
        actual = "packed" if env.packed else "scene"
    if actual != layout:
        raise ValueError(f"Expected a {layout} motion tracking deployment")
    return options


class _MeasuredStep(NamedTuple):
    """One owned transition before automatic reset, in model coordinates."""

    state: torch.Tensor
    control: torch.Tensor
    successor: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    extras: dict[str, torch.Tensor]


@register_env(
    "MotionTrackingRL-v1",
    max_episode_steps=500,
    supports_rl=True,
    supports_handwritten_demo=False,
)
class MotionTrackingEnv(BaseEnv):
    """Track a reference library with a deployment-selected physical state layout.

    Select the storage implementation once, before BaseEnv constructs its scene.
    A scene uses the Gym managers. A forward deployment owns packed MuJoCo data.
    Both expose ordered joints, the same task and pre-reset replay transitions.
    """

    default_profile: str | None = None
    packed = False

    def __new__(
        cls, cfg: EmbodiedEnvCfg | None = None, **kwargs: Any
    ) -> MotionTrackingEnv:
        if cls is MotionTrackingEnv:
            if cfg is None:
                raise ValueError("Motion tracking requires a Gym configuration")
            options = (cfg.extensions or {}).get("motion_tracking", {})
            layout = options.get("state_layout")
            if layout == "scene":
                from ._scene import SceneTrackingEnv

                cls = SceneTrackingEnv
            elif layout == "packed":
                from ._packed import PackedTrackingEnv

                cls = PackedTrackingEnv
            else:
                raise ValueError(f"Unknown motion state layout {layout!r}")
        return super().__new__(cls)

    def _options(self, cfg: EmbodiedEnvCfg) -> dict[str, Any]:
        options = dict((cfg.extensions or {}).get("motion_tracking", {}))
        layout = options.pop("state_layout", "packed" if self.packed else "scene")
        if layout != ("packed" if self.packed else "scene"):
            raise ValueError(
                "Motion state layout conflicts with the registered environment"
            )
        self.profile_key = options.setdefault("profile", self.default_profile)
        self.profile, options = _resolve_options(options)
        self.motion_joint_names = self.names = self.profile.joint_names
        return options

    def _init_tracking(
        self,
        path: str,
        urdf: str,
        options: Any,
        task: MotionTrackingCfg,
        weights: list[float],
    ) -> None:
        """Bind the ordered dataset, kinematics and observation layout once per scene."""
        self.urdf = urdf
        self.motion = MotionLibrary.from_npz(
            path,
            self.names,
            quaternion_order=getattr(options, "quaternion_order", "xyzw"),
            device=self.device,
            clips=options.clips,
        )
        if not math.isclose(self.motion.dt, self.step_dt, abs_tol=1e-9):
            raise ValueError(
                "Motion frequency differs from environment control frequency"
            )
        self.kin = TreeKinematics(urdf, self.names, device=self.device)
        limits = self.kin.position_limits
        mid = limits.mean(-1)
        half = (limits[:, 1] - limits[:, 0]) * 0.45
        self.rest = torch.tensor(
            self.profile.rest, device=self.device, dtype=torch.float32
        )
        self.scale = torch.tensor(
            self.profile.scale, device=self.device, dtype=torch.float32
        )
        self.task = MotionTrackingTask(
            self.kin,
            self.rest,
            self.scale,
            torch.stack((mid - half, mid + half), -1),
            self.rest.new_tensor(weights),
            self.profile.tracked_links,
            task,
            reference_displacement=options.reference_displacement,
            reference_orientation_history=getattr(
                options, "reference_orientation_history", False
            ),
            xy_feedback=getattr(options, "xy_feedback", False),
        )

    def _measured_step(
        self, start: dict[str, Any], action: torch.Tensor
    ) -> _MeasuredStep:
        """Adapt the physical driver's pre-reset successor to transition replay."""
        raise NotImplementedError

    @property
    def solver_steps(self) -> int:
        """Newton solver integrations in one control period."""
        return self.cfg.sim_steps_per_control * self.sim_cfg.physics_cfg.num_substeps

    @property
    def context_dim(self) -> int:
        """Physical randomization context visible to the world model."""
        return 0 if self.packed else self.task.dof + 4

    @property
    def policy_dimensions(self) -> dict[str, int]:
        """Infer layer widths from the actual task, including privileged channels."""
        task = self.task
        return dict(
            history_dim=task.observation_dim * task.cfg.history_steps,
            goal_dim=task.goal_dim,
            critic_dim=task.feature_dim
            + task.goal_dim
            + (0 if self.packed else task.dof + 5),
            action_dim=task.dof,
        )
