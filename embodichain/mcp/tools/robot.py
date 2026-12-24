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

"""Register robot tools for an attached DexSim Runtime session."""

from __future__ import annotations

from typing import Any

from dexsim.runtime import Session
from dexsim.runtime.errors import DexSimRuntimeError
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from embodichain.lab.observations.joints import SessionJointState

__all__: list[str] = []


def register_robot_tools(server: MCPServer, session: Session) -> None:
    """Expose measured control-part state through the borrowed session."""

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def embodichain_get_robot_state(
        object_ref: str,
        robot_cfg: str,
        control_part: str,
        variant: str | None = None,
    ) -> SessionJointState:
        """Read measured qpos and qvel for a scene articulation in configured control-part order.

        Supply the scene object path, a registered robot config ID, and a control
        part such as arm. For the UR5 use robot_cfg=URRobot and variant=ur5.
        """
        try:
            return session.invoke(
                "embodichain.lab.sim.dexsim_session.robot_state",
                object_ref=object_ref,
                robot_cfg=robot_cfg,
                variant=variant,
                control_part=control_part,
            )
        except DexSimRuntimeError as exc:
            raise ToolError(f"{exc.code}: {exc}") from exc

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def embodichain_solve_ik(
        object_ref: str,
        robot_cfg: str,
        control_part: str,
        end_link: str,
        targets: list[dict[str, Any]],
        variant: str | None = None,
        tcp_offset: list[float] | None = None,
        iterations: int = 200,
        restarts: int = 8,
        position_tolerance: float = 0.002,
        rotation_tolerance_deg: float = 1.0,
    ) -> dict[str, Any]:
        """Check IK for an unscaled URDF control part without moving the robot.

        Each target is an Arena-frame 4x4 pose or position and rotation_euler_deg.
        The optional TCP translation is in end-link metres. Results use the
        configured joint order and do not certify a collision-free trajectory.
        """
        try:
            return session.invoke(
                "embodichain.lab.sim.dexsim_session.ik",
                object_ref=object_ref,
                robot_cfg=robot_cfg,
                variant=variant,
                control_part=control_part,
                end_link=end_link,
                targets=targets,
                tcp_offset=tcp_offset,
                iterations=iterations,
                restarts=restarts,
                position_tolerance=position_tolerance,
                rotation_tolerance_deg=rotation_tolerance_deg,
            )
        except DexSimRuntimeError as exc:
            raise ToolError(f"{exc.code}: {exc}") from exc
