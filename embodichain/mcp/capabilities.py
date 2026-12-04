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

"""Serve capability YAMLs as MCP tools on an existing DexSim Runtime session.

``python -m embodichain.mcp.capabilities --session ID --capabilities DIR``
offers every ``*.yaml`` in DIR by its ``id``. It imports no simulation code, so
it starts in well under a second. Attach and
command run the capability loader in the World host through ``Session.invoke``;
step and read results with DexSim's own tools.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dexsim.runtime import Session
from dexsim.runtime.errors import DexSimRuntimeError
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

import yaml

__all__ = ["create_server", "main"]

_LOADER = "embodichain.lab.sim.dexsim_session.capabilities"
_CONTROL = "dexsim.kit.motion_policy.session_control"


def create_server(session: Session, capabilities: Mapping[str, str]) -> MCPServer:
    """Register the capability tools for ``capabilities`` (id -> YAML path)."""
    server = MCPServer("EmbodiChain capabilities")

    def call(module: str, **arguments: Any) -> dict[str, Any]:
        try:
            return session.invoke(module, **arguments)
        except DexSimRuntimeError as exc:
            raise ToolError(f"{exc.code}: {exc}") from exc

    def invoke(capability: str, **arguments: Any) -> dict[str, Any]:
        if capability not in capabilities:
            raise ToolError(
                f"unknown capability {capability!r}; has {sorted(capabilities)}"
            )
        return call(_LOADER, capability=capabilities[capability], **arguments)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def list_capabilities() -> list[dict[str, Any]]:
        """List the capabilities: id, description, the roles to bind to Scene paths,
        and each command with the roles or numeric fields it takes."""
        return [_summary(_read(path)) for path in capabilities.values()]

    @server.tool()
    def attach_capability(
        capability: str, robot: str, bindings: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Attach a capability's controller to the robot at Scene path ``robot``.

        ``bindings`` maps role names to Scene paths.
        """
        return invoke(capability, action="attach", robot=robot, bindings=bindings or {})

    @server.tool()
    def command_capability(
        capability: str,
        robot: str,
        command: str,
        bindings: dict[str, str] | None = None,
        values: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Send one of the capability's commands to its attached controller.

        Give the roles the command uses in ``bindings`` and numeric fields in
        ``values``. Then advance with dexsim_step_simulation until
        controllers_idle, read controller_status, and check the objects' state
        yourself.
        """
        return invoke(
            capability,
            action="command",
            robot=robot,
            command=command,
            bindings=bindings or {},
            values=values,
        )

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def controller_status(robot: str | None = None) -> dict[str, Any]:
        """State of the controller on ``robot``, or of every controller with the
        physics step they need. ``adapter_report`` is the controller's own
        progress: ``done`` means the motion finished playing, not that the task
        succeeded."""
        return call(_CONTROL, action="status", robot=robot)

    @server.tool()
    def reset_controller(robot: str) -> dict[str, Any]:
        """Restart the controller on ``robot``: drop its current command and
        resume it if it paused or failed."""
        return call(_CONTROL, action="reset", robot=robot)

    @server.tool()
    def detach_controller(robot: str) -> dict[str, Any]:
        """Remove the controller from ``robot``; the robot holds its pose and
        returns to manual control."""
        return call(_CONTROL, action="detach", robot=robot)

    return server


def _summary(cap: Mapping[str, Any]) -> dict[str, Any]:
    """What an Agent needs to call the capability."""
    commands = {
        name: (
            {"fields": template["fields"]}
            if "fields" in template
            else {"roles": sorted(_roles(template))}
        )
        for name, template in cap.get("commands", {}).items()
    }
    return {
        "id": cap["id"],
        "description": cap.get("description", ""),
        "roles": cap.get("roles", {}),
        "commands": commands,
    }


def _read(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _roles(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value[1:]} if value.startswith("$") else set()
    if isinstance(value, Mapping):
        return set().union(*map(_roles, value.values()))
    if isinstance(value, list):
        return set().union(*map(_roles, value))
    return set()


def main(argv: Sequence[str] | None = None) -> None:
    """Serve the capabilities of a directory over stdio for one session."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", required=True, help="DexSim Runtime session ID")
    parser.add_argument("--session-directory", help="DexSim discovery directory")
    parser.add_argument("--capabilities", required=True, help="Directory of YAMLs")
    args = parser.parse_args(argv)
    capabilities = {
        _read(path)["id"]: str(path.resolve())
        for path in sorted(Path(args.capabilities).glob("*.yaml"))
    }
    with Session.connect(
        args.session,
        directory=args.session_directory,
        client={"kind": "embodichain-capabilities"},
    ) as session:
        create_server(session, capabilities).run(transport="stdio")


if __name__ == "__main__":
    main()
