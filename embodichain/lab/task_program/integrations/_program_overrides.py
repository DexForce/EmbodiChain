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
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from embodichain.lab.task_program.language.authoring import normalize_task_program
from embodichain.lab.task_program.language.decoder import (
    ConfigPath,
    _clone_untrusted_value,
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

    def load(self, *, demo_skills: Mapping[str, str]) -> dict[str, object]:
        """Read the selected declaration and apply the deployment patch."""
        return _apply_program_overrides(
            _read_task_program_data(self.path), self.overrides, demo_skills=demo_skills
        )


def _segments(
    node: object, path: ConfigPath
) -> Iterator[tuple[ConfigPath, dict[str, Any]]]:
    """Walk only the child paths of canonical program nodes."""
    if type(node) is not dict:
        return
    kind = node.get("kind")
    if kind == "segment":
        yield path, node
        yield from _segments(node.get("steps"), (*path, "steps"))
    elif kind == "repeat":
        yield from _segments(node.get("body"), (*path, "body"))
    elif kind in ("sequence", "parallel"):
        field = "items" if kind == "sequence" else "branches"
        children = node.get(field)
        if type(children) is list:
            for index, child in enumerate(children):
                yield from _segments(child, (*path, field, index))


def _apply_target_overrides(program: dict[str, Any], overrides: object) -> None:
    targets = program.get("targets", {})
    if type(targets) is not dict:
        raise TypeError("Program targets must be a mapping.")
    path = f"{_OVERRIDE_PATH}.targets"
    for name, value in _mapping(
        overrides, path=path, required=frozenset(), optional=frozenset(targets)
    ).items():
        target = targets[name]
        if type(target) is not dict:
            raise TypeError(f"Program target {name!r} must be a mapping.")
        fields = (
            {"values"}
            if target.get("kind") == "cyclic_pose"
            else {"position", "quaternion_xyzw"}
        )
        patch = _mapping(
            value,
            path=f"{path}.{name}",
            required=frozenset(),
            optional=frozenset(fields),
        )
        target.update(deepcopy(dict(patch)))


def _apply_validator_overrides(
    program: dict[str, Any],
    overrides: object,
    *,
    demo_skills: Mapping[str, str],
) -> None:
    normalized = normalize_task_program(program, demo_skills=demo_skills)
    segments: dict[str, list[tuple[ConfigPath, dict[str, Any]]]] = {}
    for segment_path, segment in _segments(
        normalized.declaration.get("program"), ("program",)
    ):
        name = segment.get("name")
        if type(name) is str:
            segments.setdefault(name, []).append((segment_path, segment))
    path = f"{_OVERRIDE_PATH}.validators"
    for name, value in _mapping(
        overrides, path=path, required=frozenset(), optional=frozenset(segments)
    ).items():
        if len(segments[name]) != 1:
            raise ValueError(f"{path}.{name} must identify a unique program segment.")
        segment_path, segment = segments[name][0]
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
                index
                for index, validator in enumerate(validators)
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
            # Patch the authored mapping to preserve shorthand and diagnostic paths.
            authored = program
            for part in normalized.original_path(
                (*segment_path, "validators", matches[0])
            ):
                authored = authored[part]
            authored.update(deepcopy(dict(patch)))


def _apply_program_overrides(
    source: object, overrides: object, *, demo_skills: Mapping[str, str]
) -> dict[str, object]:
    """Apply closed deployment tuning before the ordinary program decoder."""
    program = _clone_untrusted_value(
        source, path=(), active=set(), budget=[100_000], depth=0
    )
    if type(program) is not dict:
        raise TypeError("Program component must be a mapping.")
    patch = _mapping(
        overrides,
        path=_OVERRIDE_PATH,
        required=frozenset(),
        optional=frozenset({"targets", "validators"}),
    )
    if "targets" in patch:
        _apply_target_overrides(program, patch["targets"])
    if "validators" in patch:
        _apply_validator_overrides(
            program, patch["validators"], demo_skills=demo_skills
        )
    return program
