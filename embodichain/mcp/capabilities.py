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

"""Serve capability YAMLs and registered EmbodiChain policies as MCP tools.

``python -m embodichain.mcp.capabilities --session ID --capabilities DIR``
offers the capability YAMLs in DIR, those ``prepare_capability`` wrote into
``--data-directory``, and session-attachable policies registered in
:mod:`embodichain.policy_registry`. It imports no simulation code, so it starts
in well under a second. Attach and command run the capability loader in the
World host through ``Session.invoke``; step and read results with DexSim's own
tools or ``execute_capability``.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import anyio
import yaml
from dexsim.runtime import Session
from dexsim.runtime.errors import DexSimRuntimeError
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from embodichain.policy_registry import (
    PolicySpec,
    check_robot_policy_compatibility,
    list_policy_specs,
)

__all__ = ["create_server", "main"]

_LOADER = "embodichain.lab.sim.dexsim_session.capabilities"
_CONTROL = "dexsim.kit.motion_policy.session_control"


def create_server(
    session: Session,
    directory: Path,
    data: Path,
    *,
    include_registry: bool = True,
    policy_cache_dir: Path | None = None,
) -> MCPServer:
    """Register capability tools for YAMLs in ``directory``, prepared YAMLs in
    ``data``, and session-attachable EmbodiChain registry policies."""
    server = MCPServer("EmbodiChain capabilities")

    def file_capabilities() -> dict[str, Path]:
        return _scan(directory, data)

    def registry_policies() -> dict[str, PolicySpec]:
        if not include_registry:
            return {}
        return {
            spec.policy_id: spec for spec in list_policy_specs(session_attachable=True)
        }

    def call(
        module: str, cancel: threading.Event | None = None, **arguments: Any
    ) -> dict[str, Any]:
        try:
            if cancel is None:
                return _without_negative_zero(session.invoke(module, **arguments))
            return _without_negative_zero(
                session.invoke_cancellable(module, cancel, **arguments)
            )
        except DexSimRuntimeError as exc:
            raise ToolError(f"{exc.code}: {exc}") from exc

    def find_file(capability: str) -> Path | None:
        return file_capabilities().get(capability)

    def find(capability: str) -> tuple[Path | None, PolicySpec | None]:
        file_path = find_file(capability)
        reg_spec = registry_policies().get(capability)
        if file_path is None and reg_spec is None:
            available = sorted(set(file_capabilities()) | set(registry_policies()))
            raise ToolError(f"unknown capability {capability!r}; has {available}")
        return file_path, reg_spec

    def prepared(capability: str) -> tuple[Path, dict[str, Any], PolicySpec | None]:
        path, spec = find(capability)
        if path is None:
            raise ToolError(f"{capability} needs prepare_capability first")
        cap = _read(path)
        if "prepare" in cap:
            raise ToolError(f"{capability} needs prepare_capability first")
        return path, cap, spec

    def invoke(capability: str, **arguments: Any) -> dict[str, Any]:
        path, _, _ = prepared(capability)
        return call(_LOADER, capability=str(path), **arguments)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def list_capabilities(
        robot_id: str | None = None,
        variant: str | None = None,
        family: str | None = None,
    ) -> list[dict[str, Any]]:
        """List available capabilities and session-attachable EmbodiChain policies.

        Optionally filter by integrated ``robot_id``, ``variant``, or ``family``.
        Each entry includes ``execution_mode`` (``continuous`` or ``episodic``),
        ``roles`` to bind to Scene paths, ``commands``, and ``needs_prepare``.
        """
        files = file_capabilities()
        reg = registry_policies()
        summaries: list[dict[str, Any]] = []
        seen: set[str] = set()

        for cap_id, path in sorted(files.items()):
            cap = _read(path)
            summary = _summary(cap, registry_spec=reg.get(cap_id))
            if _matches_filter(
                summary, robot_id=robot_id, variant=variant, family=family
            ):
                summaries.append(summary)
            seen.add(cap_id)

        for policy_id, spec in sorted(reg.items()):
            if policy_id in seen:
                continue
            if family is not None and spec.family != family:
                continue
            if robot_id is not None:
                compat = check_robot_policy_compatibility(
                    robot_id, spec, variant=variant
                )
                if not compat.compatible:
                    continue
            summaries.append(spec.to_capability_summary(needs_prepare=True))
        return summaries

    @server.tool()
    def prepare_capability(capability: str, device: str = "cpu") -> dict[str, Any]:
        """Download and verify models for a capability or registered EmbodiChain policy."""
        path, reg_spec = find(capability)
        if path is not None:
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
            (output / path.name).write_text(
                yaml.safe_dump(cap, sort_keys=False), encoding="utf-8"
            )
            return {"capability": capability, "directory": str(output)}

        assert reg_spec is not None
        output = data / capability
        output.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "embodichain.lab.policy._prepare_capability",
            capability,
            str(output),
            "--device",
            device,
        ]
        if policy_cache_dir is not None:
            cmd.extend(["--cache-dir", str(policy_cache_dir)])
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode:
            raise ToolError(f"prepare {capability} failed:\n{done.stderr[-4000:]}")
        return {
            "capability": capability,
            "directory": str(output),
            "robot_id": reg_spec.robot.robot_id,
            "source": "policy_registry",
        }

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def describe_command(capability: str, command: str) -> dict[str, Any]:
        """A command's template and, for a skill command, the ``goal`` keys and
        ``options`` (each with its meaning, units and frame, and options with
        their defaults) that command_capability's
        ``overrides`` can change, e.g. grasp offset, approach direction,
        pre-grasp distance, lift height, or where on a support to place."""
        return invoke(capability, action="describe", command=command)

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
        overrides: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Send one of the capability's commands to its attached controller.

        Give the roles the command uses in ``bindings`` and its numeric fields
        in ``values``. For a skill command, ``overrides`` replaces fields of
        ``goal``, ``options`` and ``motion_policy`` for this call.
        ``describe_command`` lists the fields you can change.

        ``dry_run`` checks reachability without moving or replacing the current
        motion. It returns ``{planned, error}`` directly.

        Sending a command does not advance the simulation. For atomic skills,
        advance with ``dexsim_step_simulation`` until ``controllers_idle``, read
        ``controller_status`` and check the objects' state.
        """
        return invoke(
            capability,
            action="command",
            robot=robot,
            command=command,
            bindings=bindings or {},
            values=values,
            overrides=overrides,
            dry_run=dry_run,
        )

    execution_lock = threading.Lock()

    @server.tool()
    async def execute_capability(
        capability: str,
        robot: str,
        command: str | None = None,
        bindings: dict[str, str] | None = None,
        values: dict[str, float] | None = None,
        overrides: dict[str, Any] | None = None,
        duration_s: float | None = None,
        steps: int | None = None,
        max_steps: int = 20000,
        watch: bool = True,
    ) -> dict[str, Any]:
        """Send a command as in ``command_capability``, advance the simulation and
        check the result. Omit ``command`` to advance the current motion.

        Episodic controllers with a busy signal stop at ``controllers_idle``.
        Continuous controllers run for ``steps`` or ``duration_s``, defaulting to
        the declared duration or five seconds. ``max_steps`` caps both modes.
        Other robots' controllers keep running during the call. To move two
        arms at once, send both commands with ``command_capability`` before
        advancing the simulation.

        Each host request has the Session's wall-clock request timeout.
        Completed steps are retained after cancellation or timeout.

        Returns ``state``, ``steps``, ``error`` and ``outcome``.
        For atomic skills, ``running`` means the step budget ran out before
        completion. A failed grasp sets ``state`` to ``failed``. A motion
        can finish with ``completed`` and still miss its target.

        For completed atomic skills, ``outcome`` reports ``joint_error`` (rad,
        arm vs the plan's end), each commanded object's ``pose``, ``rotation_deg``
        and ``risen`` (m, since the command), ``position_error`` (m) and
        ``angle_error_deg`` to an ``object_pose`` goal, and after a pick
        whether the object was ``grasped``.
        By default, ``moved`` lists bodies that moved over 5 mm or 3 degrees,
        their initial and final world poses (4x4), rotation and the time
        interval in which they first moved. ``disturbed`` excludes target objects
        once the controller starts the command. Set ``watch=False`` to skip both
        movement reports.
        """

        cancel = threading.Event()
        request_scope = anyio.CancelScope()

        def execute() -> dict[str, Any]:
            if not execution_lock.acquire(blocking=False):
                raise ToolError("WORLD_BUSY: a capability is still executing")
            try:
                return _execute(
                    capability,
                    robot,
                    command,
                    bindings,
                    values,
                    overrides,
                    duration_s,
                    steps,
                    max_steps,
                    watch,
                    cancel,
                    request_scope,
                )
            finally:
                execution_lock.release()

        try:
            with request_scope:
                return await anyio.to_thread.run_sync(execute, abandon_on_cancel=True)
            raise ToolError(
                "Capability request timed out. Check controller status before retrying."
            )
        finally:
            cancel.set()

    def _execute(
        capability: str,
        robot: str,
        command: str | None,
        bindings: dict[str, str] | None,
        values: dict[str, float] | None,
        overrides: dict[str, Any] | None,
        duration_s: float | None,
        steps: int | None,
        max_steps: int,
        watch: bool,
        cancel: threading.Event,
        request_scope: anyio.CancelScope,
    ) -> dict[str, Any]:
        path, cap, reg_spec = prepared(capability)
        timeout = session.info["request_timeout"]

        def set_deadline(seconds: float) -> None:
            # Only the event loop may reschedule the scope. The worker retains
            # the execution lock until the SDK observes cancellation and exits.
            request_scope.deadline = anyio.current_time() + seconds

        def request(module: str, **arguments: Any) -> dict[str, Any]:
            # The client can disconnect while resolving the capability or
            # while a request is still waiting for the World owner.
            anyio.from_thread.run_sync(set_deadline, timeout)
            if cancel.is_set():
                raise ToolError("Execution cancelled")
            try:
                return call(module, cancel, **arguments)
            finally:
                if not cancel.is_set():
                    anyio.from_thread.run_sync(set_deadline, math.inf)

        if command is not None:
            target = request(
                _LOADER,
                capability=str(path),
                action="command",
                robot=robot,
                command=command,
                bindings=bindings or {},
                values=values,
                overrides=overrides,
            )
        else:
            target = request(_CONTROL, action="status", robot=robot)

        summary = _summary(cap, registry_spec=reg_spec)
        execution_mode = summary["execution_mode"]
        default_dur = summary.get("default_duration_s")
        dt = float(target["physics_dt"])

        def _horizon_budget(fallback_s: float | None) -> int:
            if steps is not None:
                return min(max(1, int(steps)), max_steps)
            target_s = duration_s if duration_s is not None else default_dur
            if target_s is None:
                target_s = fallback_s
            if target_s is None:
                return max_steps
            return min(max(1, math.ceil(float(target_s) / dt)), max_steps)

        until_idle = execution_mode != "continuous" and target["busy"] is not None
        if until_idle and steps is None and duration_s is None:
            step_budget = max_steps
        else:
            step_budget = _horizon_budget(
                fallback_s=5.0 if execution_mode == "continuous" else None
            )
        options: dict[str, Any] = dict(action="step", dt=dt, steps=step_budget)
        if until_idle:
            options["until"] = "controllers_idle"
        if watch:
            options["watch"] = True
        stepped = request(_CONTROL, **options)
        if cancel.is_set():
            raise ToolError(f"Execution cancelled after {stepped['steps']} steps")

        robot_status = request(_CONTROL, action="status", robot=robot)
        state = robot_status["command_state"]
        hub_reason = robot_status.get("reason")
        report = robot_status.get("adapter_report") or {}
        outcome = report.get("outcome") or robot_status.get("metrics") or {}
        error = report.get("error")
        if state in ("failed", "paused"):
            error = hub_reason or error

        if (
            state == "completed"
            and isinstance(outcome, Mapping)
            and outcome.get("grasped") is False
        ):
            state = "failed"
        result: dict[str, Any] = {
            "state": state,
            "execution_mode": execution_mode,
            "steps": stepped.get("steps", step_budget),
            "error": error,
            "outcome": outcome,
        }
        if watch:
            moved = stepped["moved"]
            named = report.get("object_paths", [])
            result["moved"] = moved
            result["disturbed"] = [m for m in moved if m["object"] not in named]
        if hub_reason is not None:
            result["reason"] = hub_reason
        if "control_step" in robot_status:
            result["control_steps"] = robot_status["control_step"]
        return result

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def controller_status(robot: str | None = None) -> dict[str, Any]:
        """State of the controller on ``robot``, or of every controller with the
        physics step they need. ``adapter_report`` is the controller's own
        progress: ``completed`` means the motion finished playing, not that the task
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


def _without_negative_zero(value: Any) -> Any:
    if isinstance(value, float):
        return value + 0.0
    if isinstance(value, dict):
        return {key: _without_negative_zero(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_negative_zero(item) for item in value]
    return value


def _matches_filter(
    summary: Mapping[str, Any],
    *,
    robot_id: str | None,
    variant: str | None,
    family: str | None,
) -> bool:
    if family is not None and summary.get("family") != family:
        return False
    if robot_id is not None:
        cap_robot = summary.get("robot_id")
        if cap_robot is None or cap_robot != robot_id:
            return False
        if variant is not None:
            variants = summary.get("variants")
            if variants is not None and variant not in variants:
                return False
    return True


def _summary(
    cap: Mapping[str, Any], *, registry_spec: PolicySpec | None = None
) -> dict[str, Any]:
    """What an Agent needs to call the capability."""
    commands = {
        name: (
            {"fields": template["fields"]}
            if "fields" in template
            else {"roles": sorted(_roles(template))}
        )
        for name, template in cap.get("commands", {}).items()
    }
    execution_mode = cap.get("execution_mode")
    if execution_mode is None:
        if registry_spec is not None:
            execution_mode = registry_spec.interface.execution_mode
        elif any("fields" in t for t in cap.get("commands", {}).values()):
            execution_mode = "continuous"
        else:
            execution_mode = "episodic"
    robot_id = cap.get("robot_id") or (
        registry_spec.robot.robot_id if registry_spec is not None else None
    )
    variants = cap.get("variants")
    if (
        variants is None
        and registry_spec is not None
        and registry_spec.robot.variants is not None
    ):
        variants = list(registry_spec.robot.variants)
    family = cap.get("family") or (
        registry_spec.family if registry_spec is not None else None
    )
    summary: dict[str, Any] = {
        "id": cap["id"],
        "description": cap.get("description", ""),
        "roles": cap.get("roles", {}),
        "commands": commands,
        "execution_mode": execution_mode,
        "source": "policy_registry" if registry_spec is not None else "capability_yaml",
    }
    if robot_id is not None:
        summary["robot_id"] = robot_id
    if variants is not None:
        summary["variants"] = list(variants)
    if family is not None:
        summary["family"] = family
    if "default_duration_s" in cap:
        summary["default_duration_s"] = cap["default_duration_s"]
    elif (
        registry_spec is not None
        and registry_spec.interface.default_duration_s is not None
    ):
        summary["default_duration_s"] = registry_spec.interface.default_duration_s
    if "supports_dry_run" in cap:
        summary["supports_dry_run"] = bool(cap["supports_dry_run"])
    elif registry_spec is not None:
        summary["supports_dry_run"] = registry_spec.interface.supports_dry_run
    if "supports_outcome" in cap:
        summary["supports_outcome"] = bool(cap["supports_outcome"])
    elif registry_spec is not None:
        summary["supports_outcome"] = registry_spec.interface.supports_outcome
    if "prepare" in cap:
        summary["needs_prepare"] = True
    return summary


def _scan(directory: Path, data: Path) -> dict[str, Path]:
    """Capability YAMLs by id; a prepared copy in ``data`` replaces its template.
    Other YAMLs (Policy Specs) are skipped."""
    dir_caps = _capabilities(directory.glob("*.yaml")) if directory.is_dir() else {}
    data_caps = _capabilities(data.glob("*/*.yaml")) if data.is_dir() else {}
    return dir_caps | data_caps


def _capabilities(paths: Iterable[Path]) -> dict[str, Path]:
    found: dict[str, Path] = {}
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
    """Serve directory capabilities and registered EmbodiChain policies over stdio."""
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
    parser.add_argument(
        "--policy-cache-dir",
        type=Path,
        help="Shared policy cache directory used when preparing registry policies.",
    )
    parser.add_argument(
        "--no-registry",
        action="store_true",
        help="Disable automatic discovery from embodichain.policy_registry.",
    )
    args = parser.parse_args(argv)
    with Session.connect(
        args.session,
        directory=args.session_directory,
        client={"kind": "embodichain-capabilities"},
    ) as session:
        create_server(
            session,
            Path(args.capabilities),
            Path(args.data_directory),
            include_registry=not args.no_registry,
            policy_cache_dir=args.policy_cache_dir,
        ).run(transport="stdio")


if __name__ == "__main__":
    main()
