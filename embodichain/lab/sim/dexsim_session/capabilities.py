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

"""Attach a declared capability YAML to one robot of a DexSim Runtime session.

A capability YAML names one controller a project enables, with an adapter
``entrypoint`` (``module:Class``) or an existing Policy ``spec`` file, the scene
``roles`` it works on, ``timing``, ``models`` and ``resources`` (paths relative to
the YAML), the adapter ``config`` and named ``commands``. ``"$role"`` strings are
replaced with the Scene paths bound to those roles. Loading and binding happen
before anything is written to the World; the result is an ordinary
``ControlHub.attach`` or ``ControlHub.command`` call.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

if TYPE_CHECKING:
    from dexsim.kit.motion_policy.controllers import ControlHub
    from dexsim.runtime import SessionContext
    from dexsim.scene import Scene

_ATTACHED_KEY = "embodichain.capabilities.attached"

__all__ = [
    "attach_capability",
    "capability_controls",
    "load_capability",
    "run",
]


def load_capability(path: str | Path) -> dict[str, Any]:
    """Read and check a capability YAML.

    Args:
        path: Capability YAML file.

    Returns:
        The capability with ``models``, ``resources`` and ``spec`` as absolute paths.

    Raises:
        ValueError: If the schema version is not 1, or not exactly one of
            ``entrypoint`` and ``spec`` is set.
        FileNotFoundError: If a model, resource or Spec file does not exist.
    """
    path = Path(path).expanduser().resolve()
    cap = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cap.get("schema_version") != 1:
        raise ValueError(
            f"{path}: unsupported schema_version {cap.get('schema_version')!r}"
        )
    if ("entrypoint" in cap) == ("spec" in cap):
        raise ValueError(f"{path}: set exactly one of entrypoint and spec")
    for group in ("models", "resources"):
        cap[group] = {k: str(path.parent / v) for k, v in cap.get(group, {}).items()}
    if "spec" in cap:
        cap["spec"] = str(path.parent / cap["spec"])
    files = [*cap["models"].values(), *cap["resources"].values(), cap.get("spec")]
    missing = [f for f in files if f is not None and not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f"{path}: missing files {missing}")
    return cap


def capability_controls(
    cap: Mapping[str, Any],
    command: str,
    bindings: Mapping[str, str],
    values: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Expand one named command into the controls the adapter reads.

    A template with ``fields`` and ``control_key`` packs ``values`` in the
    declared order under that key; any other template is returned with its
    ``"$role"`` strings bound.

    Args:
        cap: Loaded capability.
        command: Command name in ``cap["commands"]``.
        bindings: Scene path for each role the template uses.
        values: Named numbers for a ``fields`` command.

    Returns:
        Controls for ``ControlHub.command``.

    Raises:
        KeyError: If the command, a bound role or a field value is unknown or missing.
    """
    commands = cap.get("commands", {})
    if command not in commands:
        raise KeyError(
            f"{cap['id']}: unknown command {command!r}; has {list(commands)}"
        )
    template = commands[command]
    if "fields" in template:
        # A numeric command: named values packed in the declared order.
        missing = [f for f in template["fields"] if f not in (values or {})]
        if missing:
            raise KeyError(f"{cap['id']}.{command}: missing values {missing}")
        return {template["control_key"]: [float(values[f]) for f in template["fields"]]}
    return _bind(template, _check_roles(cap, bindings))


def attach_capability(
    hub: ControlHub, robot: str, cap: Mapping[str, Any], bindings: Mapping[str, str]
) -> dict[str, Any]:
    """Attach the capability's adapter to ``robot``.

    A Spec capability keeps the host's drives unless it sets
    ``apply_drive_control: true``.

    Args:
        hub: Control hub of the World that holds ``robot``.
        robot: Articulation path in the hub's Scene.
        cap: Loaded capability.
        bindings: Scene path for each role the configuration uses.

    Returns:
        The controller description returned by ``ControlHub.attach``.
    """
    if "spec" in cap:
        return hub.attach(
            robot,
            spec=cap["spec"],
            apply_drive_control=cap.get("apply_drive_control", False),
        )
    return hub.attach(
        robot,
        entrypoint=cap["entrypoint"],
        config=_bind(cap.get("config", {}), _check_roles(cap, bindings)),
        physics_dt=cap["timing"]["physics_dt"],
        sim_steps_per_control=cap["timing"]["sim_steps_per_control"],
        models=cap["models"],
        resources=cap["resources"],
    )


def run(
    context: SessionContext,
    *,
    action: str,
    capability: str,
    robot: str | None = None,
    command: str | None = None,
    bindings: Mapping[str, str] | None = None,
    values: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """``Session.invoke`` entry: ``action="attach"`` or ``action="command"``.

    Args:
        context: DexSim host context supplied by ``Session.invoke``.
        action: ``"attach"`` or ``"command"``.
        capability: Capability YAML path on the host.
        robot: Articulation path in the session Scene.
        command: Command name, for ``action="command"``.
        bindings: Scene path for each role used.
        values: Named numbers for a ``fields`` command.

    Returns:
        The controller description from the hub.
    """
    from dexsim.kit.motion_policy.session_control import control_hub

    if action not in ("attach", "command"):
        raise ValueError(f"action must be 'attach' or 'command', not {action!r}")
    cap = load_capability(capability)
    bindings = bindings or {}
    hub = control_hub(context)
    attached = context.extensions.setdefault(_ATTACHED_KEY, {})
    if action == "attach":
        info = attach_capability(hub, robot, cap, bindings)
        attached[robot] = (info["controller_id"], cap["id"])
        return info
    controller_id = hub.status(robot)["controller_id"]
    if attached.get(robot) != (controller_id, cap["id"]):
        raise ValueError(
            f"{robot!r} runs {controller_id} attached without capability {cap['id']!r}"
        )
    controls = _ground_support(
        context.scene, capability_controls(cap, command, bindings, values)
    )
    return hub.command(robot, controls)


def _ground_support(scene: Scene, controls: dict[str, Any]) -> dict[str, Any]:
    """Turn a ``goal.support`` into the held object's pose on its top centre.

    Keeps the object's current orientation; its bottom ends ``clearance``
    above the support's top face.
    """
    goal = controls.get("goal", {})
    if "support" not in goal:
        return controls
    from dexsim.models import AABBPolicy

    def bounds(path: str) -> np.ndarray:
        aabb = scene.get(path).get_aabb_attr(AABBPolicy.USE_PHYSIC_BODY)
        return np.asarray(aabb, dtype=np.float64).reshape(2, 3)

    pose = np.asarray(scene.get(goal["object"]).get_world_pose(), dtype=np.float64)
    low, high = bounds(goal["support"])
    target = pose.copy()
    target[:2, 3] = (low[:2] + high[:2]) / 2
    target[2, 3] = high[2] + pose[2, 3] - bounds(goal["object"])[0, 2]
    target[2, 3] += goal.get("clearance", 0.005)
    return {
        **controls,
        "goal": {"object": goal["object"], "object_pose": target.tolist()},
    }


def _check_roles(
    cap: Mapping[str, Any], bindings: Mapping[str, str]
) -> Mapping[str, str]:
    """Reject bindings for roles the capability does not declare."""
    roles = cap.get("roles", {})
    unknown = sorted(set(bindings) - set(roles))
    if unknown:
        raise KeyError(
            f"{cap['id']}: undeclared roles {unknown}; declares {list(roles)}"
        )
    return bindings


def _bind(value: Any, bindings: Mapping[str, str]) -> Any:
    """Replace each ``"$role"`` string with its bound Scene path."""
    if isinstance(value, str) and value.startswith("$"):
        if value[1:] not in bindings:
            raise KeyError(f"role {value[1:]!r} is not bound; pass it in bindings")
        return bindings[value[1:]]
    if isinstance(value, Mapping):
        return {k: _bind(v, bindings) for k, v in value.items()}
    if isinstance(value, list):
        return [_bind(v, bindings) for v in value]
    return value
