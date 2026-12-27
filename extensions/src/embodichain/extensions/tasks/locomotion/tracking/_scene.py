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

"""Managed scene configuration for motion tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING

from embodichain.lab.gym.envs import EmbodiedEnvCfg
from embodichain.lab.gym.envs.managers.cfg import ActionTermCfg, EventCfg
from embodichain.lab.sim.cfg import (
    JointDrivePropertiesCfg,
    RigidBodyPhysicsCfg,
)
from embodichain.extensions.robots.motion import (
    TrackingProfile,
    source_collision_overrides,
)
from ..managers.actions import ReferenceJointPositionAction
from ..managers.events import randomize_motion_context

if TYPE_CHECKING:
    from ._deployment import TrackingOptions

__all__: list[str] = []


def configure_scene(
    cfg: EmbodiedEnvCfg, profile: TrackingProfile, options: TrackingOptions, urdf: str
) -> None:
    """Install task controls while preserving the deployment's material and root properties."""
    if options.domain_randomization:
        events = (
            cfg.events
            if isinstance(cfg.events, dict)
            else vars(cfg.events) if cfg.events is not None else {}
        )
        cfg.events = {
            **events,
            "motion_context": EventCfg(func=randomize_motion_context, mode="reset"),
        }
    if profile.floor is not None:
        floor = next((obj for obj in cfg.background if obj.uid == "floor"), None)
        if floor is None:
            raise ValueError("A calibrated tracking surface requires a floor object")
        floor.attrs = RigidBodyPhysicsCfg.from_dict(profile.floor)
    robot = cfg.robot
    if options.enable_self_collision:
        robot.root_props.self_collision_enabled = True
    robot.init_qpos = list(profile.rest)
    robot.build_pk_chain = False
    robot.init_qpos_joint_names = list(profile.joint_names)
    if robot.root_props.fixed_base:
        raise ValueError("Motion tracking requires a floating base")
    robot.link_attrs = {**source_collision_overrides(urdf), **(robot.link_attrs or {})}
    robot.joint_drive_props = JointDrivePropertiesCfg(
        target_mode="position",
        friction=0.0,
        limit_stiffness=robot.joint_drive_props.limit_stiffness,
        limit_damping=robot.joint_drive_props.limit_damping,
        **profile.drives,
    )
    cfg.actions = {
        "joint_position": ActionTermCfg(
            func=ReferenceJointPositionAction,
            params={
                "joint_names": list(profile.joint_names),
                "preserve_order": True,
                "offset": list(profile.rest),
                "scale": list(profile.scale),
                "clip": None,
            },
        )
    }
