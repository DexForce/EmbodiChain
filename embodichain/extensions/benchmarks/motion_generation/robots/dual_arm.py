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

"""Dual-arm robot provider for coordinated Atomic Skill benchmarks."""

from __future__ import annotations

import math
from collections.abc import Mapping

from embodichain.lab.sim.cfg import RobotCfg
from .._atomic_fixtures import (
    DUAL_UR5_INIT_POS,
    DUAL_UR5_INIT_ROT,
    create_dual_tutorial_robot_cfg,
)

from ..registry import register_robot_provider
from .base import RobotProvider

__all__ = ["DualArmProvider"]


def _optional_floats(value: object, name: str) -> list[float] | None:
    """Return an optional list of floats from a YAML value."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"robot.config.{name} must be a list of numbers.")
    return [float(item) for item in value]


class DualArmProvider(RobotProvider):
    """Build the tutorial dual-arm robot: two arms with one gripper each.

    The control parts are ``left_arm``/``right_arm`` and
    ``left_eef``/``right_eef``.  ``robot.config`` selects the arm family and
    the tutorial construction parameters, so each coordinated skill suite can
    reuse its robot. ``gripper_type: panda_hand`` selects the complete native
    Franka hand and TCP; ``robotiq_2f_140`` selects the six-joint Robotiq hand
    and its calibrated TCP. Franka defaults to Robotiq; other arms retain PGI.
    ``robot.config.tcp_z`` overrides both explicitly selected Robotiq TCPs
    while preserving their mounting rotations.
    """

    control_part = "left_arm"

    def identity_config(self) -> dict[str, object]:
        """Bind an omitted Franka hand selector to the mounted Robotiq.

        Returns:
            Copied configuration with the effective Franka hand selection.
        """
        config = super().identity_config()
        if str(config.get("robot_type", "ur5")) == "franka":
            config.setdefault("gripper_type", "robotiq_2f_140")
            if config["gripper_type"] == "robotiq_2f_140":
                config["robotiq_calibration_revision"] = 1
        return config

    def build_cfg(self) -> RobotCfg:
        """Build the configured dual-arm robot."""
        config = self.identity_config()
        robot_type = str(config.get("robot_type", "ur5"))
        solver = str(config.get("solver", "ur"))
        gripper = config.get("gripper_type")
        if solver not in {"ur", "pytorch"}:
            raise ValueError("robot.config.solver must be 'ur' or 'pytorch'.")
        effort = config.get("hand_max_effort")
        per_hand = isinstance(effort, Mapping)
        cfg = create_dual_tutorial_robot_cfg(
            robot_type=robot_type,
            uid=str(config.get("uid", f"benchmark_dual_{robot_type}")),
            urdf_name=str(config.get("urdf_name", f"benchmark_dual_{robot_type}")),
            tcp_z=(
                None
                if "tcp_z" not in config and gripper in {"panda_hand", "robotiq_2f_140"}
                else float(config.get("tcp_z", 0.15))
            ),
            gripper=gripper,
            solver=solver,
            ur_ik_nearest_weight=_optional_floats(
                config.get("ur_ik_nearest_weight"), "ur_ik_nearest_weight"
            ),
            pytorch_num_samples=int(config.get("pytorch_num_samples", 30)),
            init_pos=tuple(config.get("init_pos", DUAL_UR5_INIT_POS)),
            init_rot=tuple(config.get("init_rot", DUAL_UR5_INIT_ROT)),
            left_arm_home=_optional_floats(
                config.get("left_arm_home"), "left_arm_home"
            ),
            right_arm_home=_optional_floats(
                config.get("right_arm_home"), "right_arm_home"
            ),
            hand_stiffness=float(config.get("hand_stiffness", 1.0e3)),
            hand_damping=float(config.get("hand_damping", 1.0e2)),
            hand_max_effort=None if effort is None or per_hand else float(effort),
        )
        if per_hand:
            # Apply overrides to the composed joint names. Preserve the
            # model-specific default for any hand without an override.
            for part, value in effort.items():
                if (
                    part not in {"left_eef", "right_eef"}
                    or part not in cfg.control_parts
                ):
                    raise ValueError(f"Unknown hand control part {part!r}.")
                limit = float(value)
                if not math.isfinite(limit) or limit <= 0:
                    raise ValueError("Hand effort limits must be positive and finite.")
                for joint in cfg.control_parts[part]:
                    cfg.joint_drive_props.max_effort[joint] = limit
        return cfg


register_robot_provider("dual_arm", DualArmProvider)
