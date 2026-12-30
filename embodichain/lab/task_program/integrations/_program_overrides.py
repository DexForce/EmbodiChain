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

"""Deployment calibration of the targets and validators of a program file."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from embodichain.lab.task_program.language.authoring import (
    NormalizedTaskProgram,
    normalize_task_program,
)
from embodichain.lab.task_program.language.loader import _read_task_program_data

from .configured import _mapping

__all__: list[str] = []

_OVERRIDE_PATH = "task_program.program.overrides"
_VALIDATOR_THRESHOLDS = {
    "articulation_joint_position": frozenset({"minimum_position", "maximum_position"}),
    "object_lifted": frozenset({"minimum_lift"}),
    "object_near_relative_target": frozenset({"position_tolerance"}),
    "object_near_target": frozenset({"position_tolerance"}),
    "object_relative_position": frozenset({"position_tolerance"}),
    "object_upright": frozenset({"maximum_tilt_degrees"}),
}


@dataclass(frozen=True, slots=True)
class _ProgramComponentOverrides:
    """An owned patch to apply with the deployment's resolved Demo Skill aliases."""

    path: Path
    overrides: Mapping[str, object]

    def load(self, *, demo_skills: Mapping[str, str]) -> NormalizedTaskProgram:
        """Read the selected declaration and apply the patch with authored locations."""
        return _apply_program_overrides(
            _read_task_program_data(self.path), self.overrides, demo_skills=demo_skills
        )


def _segments(node: object) -> Iterator[dict[str, Any]]:
    """Walk only the child paths of canonical program nodes."""
    if type(node) is not dict:
        return
    kind = node.get("kind")
    if kind == "segment":
        yield node
        yield from _segments(node.get("steps"))
    elif kind == "repeat":
        yield from _segments(node.get("body"))
    elif kind in ("sequence", "parallel"):
        field = "items" if kind == "sequence" else "branches"
        children = node.get(field)
        if type(children) is list:
            for child in children:
                yield from _segments(child)


def _apply_target_overrides(program: dict[str, Any], overrides: object) -> None:
    targets = program.get("targets", {})
    if type(targets) is not dict:
        raise TypeError("Program targets must be a mapping.")
    targets = dict(targets)
    path = f"{_OVERRIDE_PATH}.targets"
    for name, value in _mapping(
        overrides, path=path, required=frozenset(), optional=frozenset(targets)
    ).items():
        target = targets[name]
        if type(target) is not dict:
            raise TypeError(f"Program target {name!r} must be a mapping.")
        is_cyclic = target.get("kind") == "cyclic_pose" or "values" in target
        fields = (
            {"values"}
            if is_cyclic
            else {"position", "quaternion_xyzw", "yaw_deg", "euler_xyz_deg"}
        )
        patch = _mapping(
            value,
            path=f"{path}.{name}",
            required=frozenset(),
            optional=frozenset(fields),
        )
        merged = dict(target)
        if not is_cyclic and any(
            k in patch for k in ("quaternion_xyzw", "yaw_deg", "euler_xyz_deg")
        ):
            for k in ("quaternion_xyzw", "yaw_deg", "euler_xyz_deg"):
                merged.pop(k, None)
        merged.update(patch)
        targets[name] = merged
    if "targets" in program:
        program["targets"] = targets


def _apply_validator_overrides(program: dict[str, Any], overrides: object) -> None:
    segments: dict[str, list[dict[str, Any]]] = {}
    for segment in _segments(program.get("program")):
        name = segment.get("name")
        if type(name) is str:
            segments.setdefault(name, []).append(segment)
    path = f"{_OVERRIDE_PATH}.validators"
    for name, value in _mapping(
        overrides, path=path, required=frozenset(), optional=frozenset(segments)
    ).items():
        if len(segments[name]) != 1:
            raise ValueError(f"{path}.{name} must identify a unique program segment.")
        segment = segments[name][0]
        validators = segment.get("validators", [])
        if type(validators) is not list:
            raise TypeError(f"Program segment {name!r} validators must be a list.")
        for kind, fields in _mapping(
            value,
            path=f"{path}.{name}",
            required=frozenset(),
            optional=frozenset(_VALIDATOR_THRESHOLDS),
        ).items():
            matches = [
                validator
                for validator in validators
                if type(validator) is dict and validator.get("kind") == kind
            ]
            validator_path = f"{path}.{name}.{kind}"
            if len(matches) != 1:
                raise ValueError(
                    f"{validator_path} must identify one existing validator."
                )
            patch = _mapping(
                fields,
                path=validator_path,
                required=frozenset(),
                optional=_VALIDATOR_THRESHOLDS[kind],
            )
            for threshold, value in patch.items():
                if value is not None and type(value) not in (int, float):
                    raise TypeError(f"{validator_path}.{threshold} must be a number.")
                matches[0][threshold] = value


def _apply_program_overrides(
    source: object, overrides: object, *, demo_skills: Mapping[str, str]
) -> NormalizedTaskProgram:
    """Apply closed deployment tuning around a single normalization pass."""
    if type(source) is not dict:
        raise TypeError("Program component must be a mapping.")
    program = dict(source)
    patch = _mapping(
        overrides,
        path=_OVERRIDE_PATH,
        required=frozenset(),
        optional=frozenset({"targets", "validators"}),
    )
    if "targets" in patch:
        _apply_target_overrides(program, patch["targets"])
    normalized = normalize_task_program(program, demo_skills=demo_skills)
    if "validators" in patch:
        _apply_validator_overrides(normalized.declaration, patch["validators"])
    return normalized
