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
offers the capability YAMLs in DIR by their ``id``, plus those
``prepare_capability`` wrote into ``--data-directory``. It imports no simulation code, so
it starts in well under a second. Attach and
command run the capability loader in the World host through ``Session.invoke``;
step and read results with DexSim's own tools.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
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


def create_server(session: Session, directory: Path, data: Path) -> MCPServer:
    """Register the capability tools for the YAMLs in ``directory`` and those
    prepared into ``data``."""
    server = MCPServer("EmbodiChain capabilities")

    def capabilities() -> dict[str, Path]:
        return _scan(directory, data)

    def call(module: str, **arguments: Any) -> dict[str, Any]:
        try:
            return session.invoke(module, **arguments)
        except DexSimRuntimeError as exc:
            raise ToolError(f"{exc.code}: {exc}") from exc

    def find(capability: str) -> Path:
        found = capabilities()
        if capability not in found:
            raise ToolError(f"unknown capability {capability!r}; has {sorted(found)}")
        return found[capability]

    def invoke(capability: str, **arguments: Any) -> dict[str, Any]:
        path = find(capability)
        if "prepare" in _read(path):
            raise ToolError(f"{capability} needs prepare_capability first")
        return call(_LOADER, capability=str(path), **arguments)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def list_capabilities() -> list[dict[str, Any]]:
        """List the capabilities: id, description, the roles to bind to Scene paths,
        and each command with the roles or numeric fields it takes.
        ``needs_prepare`` marks one whose models are not downloaded yet."""
        return [_summary(_read(path)) for path in capabilities().values()]

    @server.tool()
    def prepare_capability(capability: str) -> dict[str, Any]:
        """Download the models a policy capability needs and write its files;
        once per machine, may take minutes."""
        path = find(capability)
        cap = _read(path)
        if "prepare" not in cap:
            return {"capability": capability, "directory": str(path.parent)}
        output = data / capability
        output.mkdir(parents=True, exist_ok=True)
        script = path.parent / cap.pop("prepare")
        done = subprocess.run(
            [sys.executable, str(script), str(output)],
            capture_output=True,
            text=True,
        )
        if done.returncode:
            raise ToolError(f"prepare {capability} failed:\n{done.stderr[-4000:]}")
        (output / path.name).write_text(yaml.safe_dump(cap, sort_keys=False))
        return {"capability": capability, "directory": str(output)}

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
        **({"needs_prepare": True} if "prepare" in cap else {}),
    }


def _scan(directory: Path, data: Path) -> dict[str, Path]:
    """Capability YAMLs by id; a prepared copy in ``data`` replaces its template.
    Other YAMLs (Policy Specs) are skipped."""
    return _capabilities(directory.glob("*.yaml")) | _capabilities(
        data.glob("*/*.yaml")
    )


def _capabilities(paths: Iterable[Path]) -> dict[str, Path]:
    found = {}
    for path in sorted(paths):
        cap = _read(path)
        if not (isinstance(cap, dict) and ("entrypoint" in cap or "spec" in cap)):
            continue
        if cap["id"] in found:
            raise ToolError(
                f"capability {cap['id']!r} is in both {found[cap['id']]} and {path}"
            )
        found[cap["id"]] = path.resolve()
    return found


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
    parser.add_argument(
        "--data-directory",
        default=Path(
            os.environ.get(
                "EMBODICHAIN_DATA_ROOT", Path.home() / ".cache/embodichain_data"
            )
        )
        / "capabilities",
        help="Where prepare_capability writes models and prepared YAMLs",
    )
    args = parser.parse_args(argv)
    with Session.connect(
        args.session,
        directory=args.session_directory,
        client={"kind": "embodichain-capabilities"},
    ) as session:
        create_server(session, Path(args.capabilities), Path(args.data_directory)).run(
            transport="stdio"
        )


if __name__ == "__main__":
    main()
