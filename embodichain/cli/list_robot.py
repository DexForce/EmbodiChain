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

"""List registered robot configurations without loading their implementations."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from prettytable import PrettyTable, TableStyle

from embodichain.policy_registry import robot_policy_index
from embodichain.robot_registry import _robot_specs


def _variant_profiles(spec: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Group declared variants that share their complete control summary."""
    variants = spec.get("variants") or {}
    if not variants:
        defaults = ", ".join(
            f"{key}={value!r}"
            for key, value in sorted(spec.get("defaults", {}).items())
        )
        return [(defaults or "-", spec)]
    groups: list[tuple[list[str], Mapping[str, Any]]] = []
    classification = ("vendor", "morphology", "arm_count")
    fields = (
        "dof",
        "control_parts",
        "mimic_joints",
        "control_part_mimics",
        *classification,
    )
    for name, profile in variants.items():
        profile = {**{field: spec.get(field) for field in classification}, **profile}
        for names, existing in groups:
            if all(profile.get(field) == existing.get(field) for field in fields):
                names.append(name)
                break
        else:
            groups.append(([name], profile))
    default = spec.get("default_variant")
    groups.sort(key=lambda group: default not in group[0])
    result = []
    for names, profile in groups:
        paths = [name.partition("/") for name in names]
        if (
            all(separator for _prefix, separator, _suffix in paths)
            and len({suffix for _prefix, _separator, suffix in paths}) == 1
        ):
            versions = ", ".join(
                prefix + ("*" if name == default else "")
                for name, (prefix, _separator, _suffix) in zip(names, paths)
            )
            label = f"{versions}\n{paths[0][2]}"
        else:
            label = ", ".join(name + ("*" if name == default else "") for name in names)
        result.append((label, profile))
    return result


def _format_control_parts(spec: Mapping[str, Any]) -> str:
    """Mark each control group's independent and mimic joint counts."""
    part_mimics = spec.get("control_part_mimics")
    lines = []
    for part, count in (spec.get("control_parts") or {}).items():
        if part_mimics is None:
            label = f"{count} total"
        else:
            mimic_count = len(set(part_mimics.get(part, ())))
            label = (
                f"{count - mimic_count}+{mimic_count}m" if mimic_count else str(count)
            )
        lines.append(f"{part} ({label})")
    return "\n".join(lines) or "-"


def _format_policy_count(
    robot_id: str, policy_index: Mapping[str, Sequence[Any]] | None
) -> str:
    """Summarize registered runnable policies for one robot family."""
    if not policy_index:
        return "-"
    policies = policy_index.get(robot_id)
    if not policies:
        return "-"
    has_default = any(getattr(spec, "default_for_robot", False) for spec in policies)
    return f"{len(policies)}*" if has_default else str(len(policies))


def _format_robot_entries(
    entries: Mapping[str, Mapping[str, Any]],
    *,
    color: bool | None = None,
    width: int | None = None,
    policy_index: Mapping[str, Sequence[Any]] | None = None,
) -> str:
    """Format robot families, model-specific DOFs, control groups, mimics, and policies."""
    if color is None:
        color = "NO_COLOR" not in os.environ and sys.stdout.isatty()
    width = max(80, min(width or shutil.get_terminal_size((120, 24)).columns, 120))
    families = [
        name
        for name, spec in entries.items()
        if not (
            spec.get("variant_of") in entries
            and entries[spec["variant_of"]].get("variants")
        )
    ]
    table = PrettyTable()
    table.set_style(TableStyle.SINGLE_BORDER)
    label = "robot" if len(families) == 1 else "robots"
    table.title = f"EmbodiChain · Robot Catalog · {len(families)} {label}"
    table.field_names = [
        "Robot ID",
        "Variants",
        "Control\nDOF",
        "Control\nParts",
        "Mimic\nJoints",
        "Class",
        "Policies",
    ]
    table.align = "l"
    available_width = width - 22
    robot_id_width = max(
        12, min(18, int(available_width * 0.21), max(map(len, families), default=12))
    )
    variants_width = max(8, int(available_width * 0.14))
    dof_width = 7 if width < 100 else 9
    parts_width = max(9, int(available_width * 0.16))
    classification_width = max(8, int(available_width * 0.15))
    policies_width = 8
    mimic_width = max(
        6,
        available_width
        - robot_id_width
        - variants_width
        - dof_width
        - parts_width
        - classification_width
        - policies_width,
    )
    table.max_width = {
        "Robot ID": robot_id_width,
        "Variants": variants_width,
        "Control\nDOF": dof_width,
        "Control\nParts": parts_width,
        "Mimic\nJoints": mimic_width,
        "Class": classification_width,
        "Policies": policies_width,
    }
    # PrettyTable's header renderer truncates multiline labels. Data rows wrap
    # correctly, preserving every heading at both supported terminal widths.
    table.header = False
    table.add_row(table.field_names, divider=True)
    for index, robot_id in enumerate(sorted(families, key=str.casefold)):
        policy_summary = _format_policy_count(robot_id, policy_index)
        for profile_index, (variants, profile) in enumerate(
            _variant_profiles(entries[robot_id])
        ):
            mimics = profile.get("mimic_joints")
            if mimics is None:
                mimic_text = "-"
            elif mimics:
                mimic_text = f"{len(mimics)} total\n" + "\n".join(mimics)
            else:
                mimic_text = "None"
            dof = profile.get("dof")
            arm_count = profile.get("arm_count")
            classification_text = (
                f"Vendor: {profile.get('vendor') or '-'}\n"
                f"Shape: {profile.get('morphology') or '-'}\n"
                f"Arms: {arm_count if arm_count is not None else '-'}"
            )
            table.add_row(
                [
                    robot_id if profile_index == 0 else "",
                    variants,
                    str(dof) if dof is not None else "-",
                    _format_control_parts(profile),
                    mimic_text,
                    classification_text,
                    policy_summary if profile_index == 0 else "",
                ]
            )
        if index < len(families) - 1:
            table.add_divider()
    lines = table.get_string().splitlines()
    if lines:
        lines[0] = f"╭{lines[0][1:-1]}╮"
        lines[-1] = f"╰{lines[-1][1:-1]}╯"
    if color:
        for index, line in enumerate(lines):
            cells = line.split("│")
            if len(cells) == 9:
                for column, code in (
                    (1, "1;36"),
                    (2, "1;32"),
                    (3, "1;32"),
                    (4, "1;32"),
                    (5, "1;33"),
                    (6, "1;33"),
                    (7, "1;36"),
                ):
                    if cells[column].strip():
                        cells[column] = f"\033[{code}m{cells[column]}\033[0m"
                lines[index] = "│".join(cells)
            elif "EmbodiChain ·" in line:
                lines[index] = f"\033[1;36m{line}\033[0m"
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """List robot configurations from installed catalogs.

    Args:
        argv: Arguments excluding the command name. Uses sys.argv when omitted.
    """
    parser = argparse.ArgumentParser(
        prog="embodichain list-robot",
        description="List robot families, variants, independent control DOFs, and mimic joints.",
        epilog=(
            "Control DOF counts independent joints in default control parts. "
            "Part counts use independent+mimic notation; m marks mimic joints. "
            "Mimic Joints lists URDF followers, including passive joints outside "
            "control groups. Overlapping groups count once. * marks the default "
            "variant; '-' means unavailable metadata. DualArmRobot variants "
            "select base_robot; URRobot variants select robot_type. W1 variants "
            "combine body version with left/right hand_types; hand releases "
            "use v021 independently of the body version. bare sets "
            "with_default_eef=False. Policies lists registered runnable "
            "policies (* marks a default policy); run "
            "'embodichain playground list --robot <ID>' to inspect or launch."
        ),
    )
    parser.add_argument(
        "--with-policies",
        action="store_true",
        help="Only show robots that have at least one registered runnable policy.",
    )
    args = parser.parse_args(argv)
    try:
        entries = _robot_specs()
        policy_index = robot_policy_index()
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    if not entries:
        print("No registered robots found.")
        return
    if "DualArmRobot" in entries and not entries["DualArmRobot"].get("variants"):
        print(
            "DualArmRobot is a composition template. Supply a registered base_robot "
            "or install official presets with "
            "'python -m pip install -e . -e ./extensions' from the repository root."
        )
        entries = {
            name: spec for name, spec in entries.items() if name != "DualArmRobot"
        }
    if args.with_policies:
        entries = {
            name: spec
            for name, spec in entries.items()
            if name in policy_index or spec.get("variant_of") in policy_index
        }
        if not entries:
            print("No robots with registered policies found.")
            return
    if entries:
        print(_format_robot_entries(entries, policy_index=policy_index))


if __name__ == "__main__":
    main()


__all__: list[str] = []
