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
replaced with the Scene paths bound to those roles. A caller's ``overrides`` replace
fields of a skill command's ``goal``, ``options`` and ``motion_policy``.
The adapter checks these fields. Loading and binding happen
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
    "describe_command",
    "ground_skill",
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
    for command, template in cap.get("commands", {}).items():
        if "skills" in template or (
            "fields" not in template and not isinstance(template.get("skill"), str)
        ):
            raise ValueError(
                f"{path}: {command} must name a single skill or declare numeric fields"
            )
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
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Expand one named command into the controls the adapter reads.

    A template with ``fields`` and ``control_key`` packs ``values`` in the
    declared order under that key; any other template is returned with its
    ``"$role"`` strings bound and ``overrides`` merged in.

    Args:
        cap: Loaded capability.
        command: Command name in ``cap["commands"]``.
        bindings: Scene path for each role the template uses.
        values: Named numbers for a ``fields`` command.
        overrides: ``goal``, ``options`` or ``motion_policy`` fields merged into a
            skill command.

    Returns:
        Controls for ``ControlHub.command``.

    Raises:
        KeyError: If the command, a bound role or a field value is unknown or missing.
        ValueError: If overrides are given for a command without a single skill.
    """
    commands = cap.get("commands", {})
    if command not in commands:
        raise KeyError(
            f"{cap['id']}: unknown command {command!r}; has {list(commands)}"
        )
    template = commands[command]
    if overrides and "skill" not in template:
        raise ValueError(
            f"{cap['id']}.{command}: overrides need a single-skill command"
        )
    unknown = sorted(set(overrides or {}) - {"goal", "options", "motion_policy"})
    if unknown:
        raise KeyError(f"overrides take goal, options and motion_policy, not {unknown}")
    if "fields" in template:
        # A numeric command: named values packed in the declared order.
        missing = [f for f in template["fields"] if f not in (values or {})]
        if missing:
            raise KeyError(f"{cap['id']}.{command}: missing values {missing}")
        return {template["control_key"]: [float(values[f]) for f in template["fields"]]}
    template = _drop_other_modes(dict(template), (overrides or {}).get("goal", {}))
    if values:
        raise KeyError(
            f"{cap['id']}.{command} takes no values; set options through overrides"
        )
    controls = _merge(template, overrides or {})
    return _bind(controls, _check_roles(cap, bindings))


def _merge(base: Mapping[str, Any], changes: Mapping[str, Any]) -> dict[str, Any]:
    """``base`` with ``changes`` applied; nested mappings merge, other values replace."""
    merged = dict(base)
    for key, value in changes.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            value = _merge(merged[key], value)
        merged[key] = value
    return merged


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
    overrides: Mapping[str, Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """``Session.invoke`` entry: ``action`` ``"attach"``, ``"command"`` or ``"describe"``.

    Args:
        context: DexSim host context supplied by ``Session.invoke``.
        action: ``"attach"``, ``"command"``, or ``"describe"`` (a command's template
            and the goal keys and options its skill takes, with defaults).
        capability: Capability YAML path on the host.
        robot: Articulation path in the session Scene.
        command: Command name, for ``action="command"`` or ``"describe"``.
        bindings: Scene path for each role used.
        values: Named numbers for a ``fields`` command.
        overrides: Skill command fields to replace for this call.
        dry_run: Plan the command without moving.

    Returns:
        The controller description from the hub, the command description, or
        for ``dry_run`` ``{"planned", "error"}``.
    """
    from dexsim.kit.motion_policy.session_control import control_hub

    if action not in ("attach", "command", "describe"):
        raise ValueError(
            f"action must be 'attach', 'command' or 'describe', not {action!r}"
        )
    cap = load_capability(capability)
    if action == "describe":
        return describe_command(cap, command)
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
    controls = capability_controls(cap, command, bindings, values, overrides)
    if dry_run:
        return hub.adapter(robot).plan(controls)
    return hub.command(robot, controls)


def describe_command(cap: Mapping[str, Any], command: str) -> dict[str, Any]:
    """A command's template and, for a skill, what overrides can set."""
    commands = cap.get("commands", {})
    if command not in commands:
        raise KeyError(
            f"{cap['id']}: unknown command {command!r}; has {list(commands)}"
        )
    template = commands[command]
    if "skill" not in template:
        return {"command": command, "template": template}
    from embodichain.lab.sim.dexsim_session.skills import skill_fields

    fields = skill_fields(template["skill"])
    if template["skill"] in ("place", "move_held_object"):
        fields["goal"] |= _SUPPORT_GOAL
    if "grasp_offset" in template.get("goal", {}):
        fields["goal"] |= _GRASP_TURN
    fields["goal_modes"] = [
        sorted(mode) for mode in _GOAL_MODES if mode & fields["goal"].keys()
    ]
    end_link = cap.get("config", {}).get("end_link")
    return {
        "command": command,
        "template": template,
        "end_effector": end_link,
        "overridable": fields,
    }


# Goal keys of a place on a support: _ground_support turns them into ``object_pose``.
_SUPPORT_GOAL = {
    "support": "scene path of the surface to place the held object on; it goes to the top face's centre",
    "clearance": "gap (m) between the object's bottom and the support's top face",
    "support_offset": "[dx, dy] world shift (m) from the centre of the support's top face",
    "yaw": "rotation (rad) about world z added to the held object's current orientation",
    "upright": "set the object flat: turn its axis nearest world up onto world up, keeping its heading (default true)",
}


# Goal keys of a pick that turn its configured grasp: _tilt_grasp folds them into ``grasp_offset``.
_GRASP_TURN = {
    "grasp_yaw": "rotation (rad) of the configured grasp about the object's up axis, e.g. to turn the jaws",
    "tilt": "[tx, ty] rotation (rad) of the grasp about world x then y, around the object's centre; "
    "the approach follows it. Tilt about the axis the jaws close along so both fingers stay level",
}


# Goal keys by how they give a skill's target. A goal override in one mode drops the
# template's keys of the others, e.g. ``object_pose`` drops ``support: $destination``.
_GOAL_MODES = (
    {"pose"},
    {"poses"},
    {"offset"},
    {"object_pose"},
    {"grasp_pose"},
    {"grasp_offset", *_GRASP_TURN},
    {"target"},
    {"targets"},
    set(_SUPPORT_GOAL),
)


def _drop_other_modes(
    template: dict[str, Any], goal: Mapping[str, Any]
) -> dict[str, Any]:
    """``template`` without the goal keys of the modes ``goal`` does not use."""
    modes = [mode for mode in _GOAL_MODES if mode & set(goal)]
    if not modes:
        return template
    other = set().union(*_GOAL_MODES) - set().union(*modes)
    return {
        **template,
        "goal": {k: v for k, v in template.get("goal", {}).items() if k not in other},
    }


def ground_skill(scene: Scene, controls: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve a support placement or grasp rotation against the current scene.

    Args:
        scene: Host scene containing the bound object and support paths.
        controls: One skill command with bound roles and merged overrides.

    Returns:
        Controls with a concrete object pose or grasp offset where requested.
        Other goals pass through unchanged.
    """
    return _tilt_grasp(scene, _ground_support(scene, controls))


def _ground_support(scene: Scene, controls: Mapping[str, Any]) -> Mapping[str, Any]:
    """Turn a ``goal.support`` into the held object's pose on the support's top.

    The object goes to the top face's centre, moved by ``support_offset``
    (world ``[dx, dy]``) and turned ``yaw`` radians about world z from its
    current orientation; its bottom ends ``clearance`` above the top face.
    With ``upright`` (default true) the object axis nearest world up is first
    turned onto world up by the smallest rotation, so a tilt from the grasp
    does not land it on an edge.
    """
    goal = controls.get("goal", {})
    if "support" not in goal:
        return controls
    unknown = sorted(set(goal) - {"object", "yaw_free", *_SUPPORT_GOAL})
    if unknown:
        raise ValueError(
            f"place on a support takes {['object', *_SUPPORT_GOAL]}, not {unknown}; "
            "set the position with support_offset ([dx, dy] from the top face's centre)"
        )
    from dexsim.models import AABBPolicy
    from dexsim.scene import SpawnedArticulation

    from embodichain.compute.geometry.placement_dimensions import (
        vertical_placement_bounds,
    )

    obj = scene.get(goal["object"])
    pose = np.asarray(obj.get_world_pose(), dtype=np.float64)
    aabb = scene.get(goal["support"]).get_aabb_attr(AABBPolicy.USE_PHYSIC_BODY)
    low, high = np.asarray(aabb, dtype=np.float64).reshape(2, 3)
    target = pose.copy()
    c, s = np.cos(goal.get("yaw", 0.0)), np.sin(goal.get("yaw", 0.0))
    rotation = pose[:3, :3]
    if goal.get("upright", True):  # tilt in the grip would land the object on an edge
        column = int(np.abs(rotation[2]).argmax())
        up = rotation[:, column] * np.sign(rotation[2, column])
        x, y, z = np.cross(up, (0.0, 0.0, 1.0))
        k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        rotation = (np.eye(3) + k + k @ k / (1.0 + up[2])) @ rotation
    target[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ rotation
    target[:2, 3] = (low[:2] + high[:2]) / 2 + np.asarray(
        goal.get("support_offset", (0, 0))
    )
    if isinstance(obj, SpawnedArticulation):
        vertices, _ = obj.get_link_mesh(obj.get_root_link_name(), "collision")
    else:
        vertices, _ = obj.get_mesh("collision")
    bottom, _ = vertical_placement_bounds(vertices, target[:3, :3], axis_aligned=False)
    target[2, 3] = high[2] + goal.get("clearance", 0.005) - bottom
    return {
        **controls,
        "goal": {
            "object": goal["object"],
            "object_pose": target.tolist(),
            **({"yaw_free": goal["yaw_free"]} if "yaw_free" in goal else {}),
        },
    }


def _tilt_grasp(scene: Scene, controls: Mapping[str, Any]) -> Mapping[str, Any]:
    """Apply a pick's ``goal.grasp_yaw`` and ``goal.tilt`` ``[tx, ty]`` to its ``grasp_offset``.

    The configured grasp turns ``grasp_yaw`` radians about the object's up
    axis, then ``tx`` and ``ty`` radians about world x and y around the
    object's centre; the pick approaches along the tilted grasp's +Z.
    """
    goal = controls.get("goal", {})
    if not _GRASP_TURN.keys() & goal.keys():
        return controls
    import torch

    from embodichain.lab.sim.dexsim_session.skills import relabel_up

    obj = np.asarray(scene.get(goal["object"]).get_world_pose(), dtype=np.float64)
    frame = obj @ relabel_up(torch.as_tensor(obj)).numpy()
    c, s = np.cos(goal.get("grasp_yaw", 0.0)), np.sin(goal.get("grasp_yaw", 0.0))
    yaw = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    eef = frame @ yaw @ np.asarray(goal["grasp_offset"], dtype=np.float64)
    (cx, sx), (cy, sy) = [(np.cos(a), np.sin(a)) for a in goal.get("tilt", (0.0, 0.0))]
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    turn = np.eye(4)
    turn[:3, :3] = ry @ rx
    turn[:3, 3] = obj[:3, 3] - turn[:3, :3] @ obj[:3, 3]
    tilted = turn @ eef
    goal = {k: v for k, v in goal.items() if k not in _GRASP_TURN}
    goal["grasp_offset"] = (np.linalg.inv(frame) @ tilted).tolist()
    return {**controls, "goal": goal}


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
