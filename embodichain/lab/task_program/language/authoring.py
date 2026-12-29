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

"""Deterministic authoring shorthand expansion into the strict Task Program AST."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any

__all__ = [
    "NormalizedTaskProgram",
    "REGISTERED_CALL_SHORTHANDS",
    "normalize_task_program",
]

REGISTERED_CALL_SHORTHANDS: Mapping[str, str] = MappingProxyType(
    {
        "slide": "simulation.articulation_link_slide",
        "park": "simulation.park",
        "pour": "simulation.pour",
        "move_end_effector": "simulation.move_end_effector",
        "axis_align": "simulation.axis_align",
        "place_relative": "simulation.place_relative",
        "push_object": "simulation.push_object",
        "press": "simulation.press",
        "twist": "simulation.twist",
        "open_door": "simulation.open_door",
        "coordinated_transport": "simulation.coordinated_transport",
    }
)
"""Closed shorthand action aliases expanding to allowlisted registered calls."""

_IDENTITY_QUATERNION_XYZW = (0.0, 0.0, 0.0, 1.0)


def _clean_zero(value: float) -> float:
    """Normalize negative zero so equivalent poses produce identical floats."""
    return 0.0 if value == 0.0 else value


def _euler_xyz_deg_to_quat_xyzw(
    roll_deg: float, pitch_deg: float, yaw_deg: float
) -> list[float]:
    """Convert XYZ Euler angles in degrees to a unit XYZW quaternion.

    Matches :func:`embodichain.utils.math.quat_from_euler_xyz` without
    importing ``torch``.
    """
    half_r = math.radians(roll_deg) * 0.5
    half_p = math.radians(pitch_deg) * 0.5
    half_y = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(half_r), math.sin(half_r)
    cp, sp = math.cos(half_p), math.sin(half_p)
    cy, sy = math.cos(half_y), math.sin(half_y)
    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp
    return [_clean_zero(qx), _clean_zero(qy), _clean_zero(qz), _clean_zero(qw)]


@dataclass(frozen=True, slots=True)
class NormalizedTaskProgram:
    """Owned canonical declaration and canonical-to-authored diagnostic paths."""

    declaration: dict[str, Any]
    source_map: Mapping[tuple[str | int, ...], tuple[str | int, ...]]

    def __deepcopy__(self, memo: dict[int, Any]) -> NormalizedTaskProgram:
        """Copy configuration metadata without pickling mapping proxies."""
        return NormalizedTaskProgram(deepcopy(self.declaration, memo), self.source_map)

    def original_path(self, path: tuple[str | int, ...]) -> tuple[str | int, ...]:
        """Translate the longest known canonical prefix back to its input."""
        for size in range(len(path), -1, -1):
            if path[:size] in self.source_map:
                return (*self.source_map[path[:size]], *path[size:])
        return path


def normalize_task_program(
    data: object, *, demo_skills: Mapping[str, str] | None = None
) -> NormalizedTaskProgram:
    """Expand bounded, inert shorthand without resolving live providers.

    Args:
        data: JSON/YAML-shaped program, including its trusted integration.
        demo_skills: Explicit alias-to-registered-call mapping from a deployment.

    Returns:
        Independently owned canonical data and source locations. Canonical
        programs retain their original structure and therefore their identity.
    """
    from .decoder import TaskProgramDecodeError, _clone_untrusted_value

    owned = _clone_untrusted_value(
        data, path=(), active=set(), budget=[100_000], depth=0
    )
    locations = {(): ()}

    def fail(path, message, *, code: str = "invalid_shorthand"):
        raise TaskProgramDecodeError(code, path, message)

    def pose_orientation(value: dict[str, Any], original, canonical) -> dict[str, Any]:
        result = dict(value)
        orientation_keys = [
            key
            for key in ("quaternion_xyzw", "yaw_deg", "euler_xyz_deg")
            if key in result
        ]
        if len(orientation_keys) > 1:
            fail(
                original,
                "Specify at most one of 'quaternion_xyzw', 'yaw_deg', or "
                "'euler_xyz_deg'.",
                code="ambiguous_orientation",
            )
        if not orientation_keys:
            if "position" in result:
                result["quaternion_xyzw"] = list(_IDENTITY_QUATERNION_XYZW)
                locations[(*canonical, "quaternion_xyzw")] = original
            return result
        key = orientation_keys[0]
        if key == "yaw_deg":
            yaw = result.pop("yaw_deg")
            if type(yaw) not in (int, float) or not math.isfinite(float(yaw)):
                fail(
                    (*original, "yaw_deg"),
                    "yaw_deg must be a finite number.",
                    code="invalid_number",
                )
            result["quaternion_xyzw"] = _euler_xyz_deg_to_quat_xyzw(
                0.0, 0.0, float(yaw)
            )
            locations[(*canonical, "quaternion_xyzw")] = (*original, "yaw_deg")
        elif key == "euler_xyz_deg":
            angles = result.pop("euler_xyz_deg")
            if type(angles) is not list or len(angles) != 3:
                fail(
                    (*original, "euler_xyz_deg"),
                    "euler_xyz_deg must contain exactly three numbers [rx, ry, rz].",
                    code="invalid_pose_shape",
                )
            for idx, angle in enumerate(angles):
                if type(angle) not in (int, float) or not math.isfinite(float(angle)):
                    fail(
                        (*original, "euler_xyz_deg", idx),
                        "euler_xyz_deg components must be finite numbers.",
                        code="invalid_number",
                    )
            result["quaternion_xyzw"] = _euler_xyz_deg_to_quat_xyzw(
                float(angles[0]), float(angles[1]), float(angles[2])
            )
            locations[(*canonical, "quaternion_xyzw")] = (*original, "euler_xyz_deg")
        return result

    def target_entry(value, original, canonical):
        locations[canonical] = original
        if type(value) is not dict:
            return value
        result = dict(value)
        if "kind" not in result:
            if "values" in result:
                result["kind"] = "cyclic_pose"
                locations[(*canonical, "kind")] = original
            elif "entity" in result:
                result["kind"] = "scene_relative"
                locations[(*canonical, "kind")] = original
            elif "position" in result:
                result["kind"] = "pose"
                locations[(*canonical, "kind")] = original
        kind = result.get("kind")
        if kind in ("pose", "scene_relative"):
            return pose_orientation(result, original, canonical)
        if kind == "cyclic_pose" and type(result.get("values")) is list:
            result["values"] = [
                (
                    pose_orientation(
                        item, (*original, "values", idx), (*canonical, "values", idx)
                    )
                    if type(item) is dict
                    else item
                )
                for idx, item in enumerate(result["values"])
            ]
        return result

    def reference(value, original, canonical):
        if type(value) is str:
            locations[canonical] = original
            locations[(*canonical, "target")] = original
            return {"kind": "target_ref", "target": value}
        return value

    def call(value, original, canonical, *, generated_kind=False):
        locations[canonical] = original
        if type(value) is not dict:
            return value
        result = dict(value)
        if generated_kind:
            locations[(*canonical, "kind")] = original
        call_kind = result.get("kind")
        if call_kind == "demo_skill":
            if set(result) - {"kind", "skill", "roles", "resources"}:
                fail(original, "Demo Skill accepts only skill, roles and resources.")
            alias = result.get("skill")
            if type(alias) is not str or alias not in (demo_skills or {}):
                fail(
                    (*original, "skill"),
                    f"Unknown Demo Skill {alias!r}; select a registered deployment alias.",
                )
            result = {
                "kind": "registered",
                "call_id": demo_skills[alias],
                "arguments": result.get("roles", {}),
                "resources": result.get("resources", {}),
            }
            locations[(*canonical, "arguments")] = (*original, "roles")
        elif generated_kind and call_kind in REGISTERED_CALL_SHORTHANDS:
            call_id = REGISTERED_CALL_SHORTHANDS[call_kind]
            result.pop("kind")
            has_resources = "resources" in result
            resources = result.pop("resources", None)
            arguments = result
            locations[(*canonical, "call_id")] = original
            locations[(*canonical, "arguments")] = original
            for arg_key in arguments:
                locations[(*canonical, "arguments", arg_key)] = (*original, arg_key)
            result = {
                "kind": "registered",
                "call_id": call_id,
                "arguments": arguments,
            }
            if has_resources:
                locations[(*canonical, "resources")] = (*original, "resources")
                result["resources"] = resources
        for name in ("at", "final_target"):
            if name in result:
                result[name] = reference(
                    result[name], (*original, name), (*canonical, name)
                )
        return result

    def policy(value, original, canonical):
        locations[canonical] = original
        if type(value) is dict and "kind" not in value and len(value) == 1:
            kind, fields = next(iter(value.items()))
            if type(fields) is not dict:
                fail(original, "A policy requires a field mapping.")
            if "kind" in fields:
                fail(original, "A shorthand policy cannot override its kind.")
            original = (*original, kind)
            locations[canonical] = original
            locations[(*canonical, "kind")] = original
            value = {"kind": kind, **fields}
        if type(value) is dict and "at" in value:
            value = dict(value)
            value["at"] = reference(value["at"], (*original, "at"), (*canonical, "at"))
        return value

    def node(value, original, canonical):
        locations[canonical] = original
        if type(value) is list:
            if len(value) == 1:
                return node(value[0], (*original, 0), canonical)
            return {
                "kind": "sequence",
                "items": [
                    node(item, (*original, i), (*canonical, "items", i))
                    for i, item in enumerate(value)
                ],
            }
        if type(value) is not dict:
            return value
        value = dict(value)
        kind = value.get("kind")
        if kind is None:
            if "segment" in value:
                if set(value) - {
                    "segment",
                    "steps",
                    "instruction",
                    "contract",
                    "post",
                    "validators",
                }:
                    fail(original, "Unknown segment fields.")
                value = {"kind": "segment", "name": value.pop("segment"), **value}
                locations[(*canonical, "name")] = (*original, "segment")
            elif len(value) == 1:
                name, fields = next(iter(value.items()))
                if type(fields) is not dict:
                    fail(original, "A node or action requires a field mapping.")
                if "kind" in fields:
                    fail(original, "A shorthand node cannot override its kind.")
                original = (*original, name)
                locations[canonical] = original
                if name in ("repeat", "parallel", "sequence"):
                    value = {"kind": name, **fields}
                else:
                    return {
                        "kind": "invoke",
                        "call": call(
                            {"kind": name, **fields},
                            original,
                            (*canonical, "call"),
                            generated_kind=True,
                        ),
                    }
            else:
                if set(value) & {
                    "body",
                    "count",
                    "items",
                    "call",
                    "branches",
                    "steps",
                    "name",
                }:
                    return value
                fail(original, "An action item must contain exactly one action name.")
            kind = value["kind"]
        if kind == "sequence" and type(value.get("items")) is list:
            value["items"] = [
                node(item, (*original, "items", i), (*canonical, "items", i))
                for i, item in enumerate(value["items"])
            ]
        elif kind == "segment":
            value["steps"] = node(
                value.get("steps"), (*original, "steps"), (*canonical, "steps")
            )
            for name in ("post", "validators"):
                if type(value.get(name)) is list:
                    value[name] = [
                        policy(item, (*original, name, i), (*canonical, name, i))
                        for i, item in enumerate(value[name])
                    ]
        elif kind == "repeat":
            value["body"] = node(
                value.get("body"), (*original, "body"), (*canonical, "body")
            )
        elif kind == "parallel" and type(value.get("branches")) is list:
            value["branches"] = [
                node(item, (*original, "branches", i), (*canonical, "branches", i))
                for i, item in enumerate(value["branches"])
            ]
        elif kind == "invoke":
            value["call"] = call(
                value.get("call"), (*original, "call"), (*canonical, "call")
            )
        return value

    if type(owned) is dict:
        if "program" in owned and "targets" not in owned:
            owned["targets"] = {}
            locations[("targets",)] = ()
        if type(owned.get("targets")) is dict:
            owned["targets"] = {
                target_id: target_entry(
                    entry, ("targets", target_id), ("targets", target_id)
                )
                for target_id, entry in owned["targets"].items()
            }
        if "program" in owned:
            owned["program"] = node(owned["program"], ("program",), ("program",))
    return NormalizedTaskProgram(owned, MappingProxyType(locations))
