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

"""Execution-free physical hand binding shared by embodiment composition."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
import re

from embodichain.robot_registry import resolve_gripper_defaults
from embodichain.robot_registry import _validate_gripper_transform
from embodichain.toolkits.urdf_assembly.name_normalizer import NameNormalizer

__all__: list[str] = []


def _expand_grippers(
    simulation: dict, profile: dict | None, declarations: object
) -> None:
    """Expand explicitly selected hands without assets, Robot classes or backends."""
    if not isinstance(declarations, Mapping):
        raise TypeError("embodiment.grippers must be a mapping.")
    if "robots" in simulation:
        # Mount each hand only on its owner. Two robots may use the same
        # native group and the same unprefixed URDF joint names.
        robots = simulation["robots"]
        if (
            not isinstance(robots, list)
            or not all(isinstance(r, dict) and r.get("uid") for r in robots)
            or len({r["uid"] for r in robots}) != len(robots)
        ):
            raise ValueError(
                "Grippers on independent robots require distinct robot UIDs"
            )
        groups = {r["uid"]: {} for r in robots}
        for instance, decl in declarations.items():
            if not isinstance(decl, Mapping) or decl.get("robot_uid") not in groups:
                raise ValueError(f"{instance}: specify the owning robot_uid")
            groups[decl["robot_uid"]][instance] = {
                k: v for k, v in decl.items() if k != "robot_uid"
            }
        combined = {}
        for robot in robots:
            selected = groups[robot["uid"]]
            if selected:
                _expand_grippers(robot, None, selected)
                combined.update(robot["gripper_bindings"])
        if profile is not None:
            _bind_endpoints(profile, combined, independent=True)
        return
    bindings = {}
    urdf = simulation.get("urdf_cfg", {})
    prefixes = NameNormalizer.resolve_component_prefixes(urdf.get("component_prefix"))
    normalizer = NameNormalizer(
        urdf.get("name_case", {"joint": "original", "link": "original"})
    )
    controls = simulation.setdefault("control_parts", {})
    components = urdf.get("components", [])
    if isinstance(components, dict):
        components = [{"component_type": k, **v} for k, v in components.items()]
    else:
        components = deepcopy(components)
    for instance, raw in declarations.items():
        if type(instance) is not str or not instance or not isinstance(raw, Mapping):
            raise ValueError("Grippers need explicit instance IDs and mapping values.")
        allowed = {
            "class_type",
            "variant",
            "mode",
            "component_type",
            "motion_part",
            "control_part",
            "transform",
            "root_from_tcp",
            "root_from_contact_frame",
            "commands",
            "control_joint_names",
        }
        unknown = raw.keys() - allowed
        if (
            unknown
            or not {"class_type", "mode", "motion_part", "control_part"} <= raw.keys()
        ):
            raise ValueError(
                f"Invalid gripper binding {instance!r}; unsupported fields: {sorted(unknown)}"
            )
        defaults = resolve_gripper_defaults(
            raw["class_type"], variant=raw.get("variant")
        )
        mode = raw["mode"]
        if mode not in ("mounted", "existing"):
            raise ValueError("Gripper mode must be mounted or existing.")
        if mode == "existing" and "transform" in raw:
            raise ValueError(
                "Existing grippers cannot declare another mount transform."
            )
        component = raw.get("component_type")
        if mode == "mounted":
            if not component:
                raise ValueError("Mounted grippers require component_type.")
            if any(x["component_type"] == component for x in components):
                raise ValueError(
                    f"Gripper {instance!r} duplicates component {component!r}."
                )
            transform = _validate_gripper_transform(
                raw.get(
                    "transform",
                    ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
                )
            )
            components.append(
                {
                    "component_type": component,
                    "urdf_path": defaults["fpath"],
                    "transform": transform,
                    **(
                        {
                            "source_root_link": defaults["root_link"],
                            "mesh_paths": defaults.get("mesh_paths", {}),
                        }
                        if defaults.get("extract_subtree")
                        else {}
                    ),
                }
            )
        names = defaults["control_parts"]["eef"]
        selected = list(raw.get("control_joint_names", names))
        if (
            not selected
            or len(set(selected)) != len(selected)
            or not set(selected) <= set(names)
        ):
            raise ValueError(
                "control_joint_names must select distinct native hand joints."
            )
        prefix = prefixes.get(component)
        mapped = {n: normalizer.component_name("joint", n, prefix) for n in names}
        part = raw["control_part"]
        if part in controls:
            raise ValueError(
                f"Gripper {instance!r} owns control_parts.{part}; remove its duplicate."
            )
        controls[part] = [mapped[n] for n in selected]
        if mode == "mounted":
            drives = simulation.setdefault("joint_drive_props", {})
            for field, default in defaults["joint_drive_props"].items():
                if field == "drive_type":
                    drives.setdefault(field, default)
                    continue
                explicit = drives.get(field)
                if field in drives and not isinstance(explicit, Mapping):
                    continue
                values = drives.setdefault(field, {})
                for native, actual in mapped.items():
                    if not any(
                        pattern == part or re.fullmatch(pattern, actual)
                        for pattern in values
                    ):
                        if isinstance(default, Mapping):
                            matches = [
                                value
                                for pattern, value in default.items()
                                if pattern == "eef" or re.fullmatch(pattern, native)
                            ]
                            if len(matches) > 1:
                                raise ValueError(
                                    f"Ambiguous native gripper drive patterns for {native!r}."
                                )
                            if not matches:
                                continue
                            value = matches[0]
                        else:
                            value = default
                        values[actual] = deepcopy(value)
        if defaults.get("limit_overrides"):
            limits = simulation.setdefault("qpos_limits", {})
            if isinstance(limits, dict):
                for native, value in defaults["limit_overrides"].items():
                    if not any(
                        re.fullmatch(pattern, mapped[native]) for pattern in limits
                    ):
                        limits[mapped[native]] = deepcopy(value)
        for command, values in raw.get("commands", {}).items():
            if (
                not isinstance(values, Mapping)
                or set(values) != set(names)
                or any(
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not math.isfinite(v)
                    for v in values.values()
                )
            ):
                raise ValueError(
                    "Each explicit command must cover all native hand joints with finite positions."
                )
            defaults["joint_commands"][command] = dict(values)
        for values in defaults["joint_commands"].values():
            for joint, value in values.items():
                low, high = defaults["qpos_limits"][joint]
                if not low <= value <= high:
                    raise ValueError(
                        f"Gripper command exceeds {joint!r} source limits."
                    )
        if "root_from_tcp" in raw:
            defaults["default_root_from_tcp"] = _validate_gripper_transform(
                raw["root_from_tcp"]
            )
        if "root_from_contact_frame" in raw:
            defaults["root_from_contact_frame"] = _validate_gripper_transform(
                raw["root_from_contact_frame"]
            )
        defaults["binding"] = {"instance": instance, **deepcopy(dict(raw))}
        bindings[instance] = {
            "declaration": deepcopy(dict(raw)),
            "defaults": defaults,
            "joint_names": mapped,
            "link_names": {
                n: normalizer.component_name("link", n, prefix)
                for n in defaults["collision_links"]
            },
            "control_joint_names": selected,
            "reference_link": (
                normalizer.component_name("link", defaults["reference_link"], prefix)
                if defaults.get("reference_link")
                else None
            ),
            "root_link": normalizer.component_name(
                "link", defaults["root_link"], prefix
            ),
        }
        explicit_tcp = (
            (simulation.get("solver_cfg") or {}).get(raw["motion_part"], {}).get("tcp")
        )
        if explicit_tcp is not None:
            bindings[instance]["explicit_solver_tcp"] = _validate_gripper_transform(
                explicit_tcp
            )
    if any(x["declaration"]["mode"] == "mounted" for x in bindings.values()):
        simulation.setdefault("urdf_cfg", {})["components"] = components
    simulation["gripper_bindings"] = bindings
    if profile is not None:
        _bind_endpoints(profile, bindings, independent=False)


def _bind_endpoints(profile: dict, bindings: dict, *, independent: bool) -> None:
    """Expose hand presets by logical ID while retaining native installation data."""
    presets = profile.setdefault("command_presets", [])
    services = profile.setdefault("runtime_services", {})
    generators = services.setdefault("grasp_pose_generators", {})
    authored_presets = {preset["preset_id"] for preset in presets}
    policies = deepcopy(generators)
    generated_presets = {}
    generated_parts = set()
    for resource in profile.get("resources", []):
        for endpoint in resource.get("endpoints", []):
            instance = endpoint.pop("gripper", None)
            if instance is None:
                continue
            if instance not in bindings:
                raise ValueError(f"Unknown endpoint gripper {instance!r}.")
            binding = bindings[instance]
            part = instance if independent else binding["declaration"]["control_part"]
            if endpoint[
                "control_part"
            ] != part or "interaction.grasp" not in endpoint.get("capabilities", []):
                raise ValueError(
                    "Gripper references require an explicit matching grasp endpoint."
                )
            preset_id = endpoint.setdefault("command_preset", f"gripper.{instance}")
            if preset_id in authored_presets or (
                preset_id in generated_presets
                and generated_presets[preset_id] != instance
            ):
                raise ValueError(
                    f"Gripper {instance!r} duplicates explicit command preset {preset_id!r}."
                )
            defaults = binding["defaults"]
            if preset_id not in generated_presets:
                presets.append(
                    {
                        "preset_id": preset_id,
                        "control_part": part,
                        "commands": {
                            key: [value[n] for n in binding["control_joint_names"]]
                            for key, value in defaults["joint_commands"].items()
                        },
                    }
                )
                generated_presets[preset_id] = instance
            if part in generated_parts:
                continue
            generated_parts.add(part)
            policy = policies.get(part, {})
            if set(policy) - {
                "kind",
                "sample_count",
                "approach_direction_samples",
                "approach_deviation_angle",
                "validation_approach_directions",
                "validation_support_up_axis",
                "validation_physics_config",
                "max_candidates",
                "center_mode",
                "tcp_symmetry",
                "point_spacing",
                "min_opening_width",
                "max_opening_width",
                "filter_ground_collision",
                "force_refresh",
            }:
                raise ValueError(
                    "A bound gripper owns generator physical data; only policy fields may be repeated."
                )
            supported = defaults["grasp_generators"]
            if not supported and not policy:
                generators.pop(part, None)
                continue
            selected_kind = policy.get("kind")
            if selected_kind is None:
                if len(supported) != 1:
                    raise ValueError(
                        "A grasp endpoint must explicitly select one declared generator kind."
                    )
                selected_kind = supported[0]
            if selected_kind not in supported:
                raise ValueError(
                    f"Gripper {instance!r} does not declare generator {selected_kind!r}."
                )
            generators[part] = {
                "kind": selected_kind,
                **policy,
                "gripper": deepcopy(defaults),
            }
