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

"""Resolve reusable environment and embodiment Gym components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import math
from numbers import Real
import os
from pathlib import Path

from embodichain.utils.config_paths import (
    resolve_component_path,
    resolve_config_path,
)
from embodichain.utils.utility import load_config

from .composition import ResolvedGymComponents as _ResolvedGymComponents

__all__: list[str] = []

_EMBODIMENT_OVERRIDE_FIELDS = frozenset(
    {"uid", "init_pos", "init_rot", "init_qpos", "init_qpos_joint_names"}
)
_EMBODIMENT_CALIBRATION_FIELDS = frozenset(
    {"joint_drive_props", "link_attrs", "grippers", "root_props", "urdf_attachments"}
)
_DRIVE_GAIN_OVERRIDE_FIELDS = frozenset({"stiffness", "damping"})
_DRIVE_RULE_OVERRIDE_FIELDS = frozenset({"target_mode", "passive_damping"})
_GRIPPER_COMMAND_OVERRIDE_NAMES = frozenset({"open", "grasp"})
# A reusable simulation may provide launch defaults. Deployment overrides
# are independent of the component-owned solver and timestep.
_LAUNCH_DEFAULTS = frozenset({"device", "headless", "renderer", "scene_node_capacity"})
_ENVIRONMENT_COMPONENT_FIELDS = _LAUNCH_DEFAULTS | frozenset(
    {
        "max_episodes",
        "demo_max_attempts",
        "max_episode_steps",
        "num_envs",
        "arena_space",
        "physics",
        "physics_config",
        "enable_ground_plane",
        "render_cfg",
        "visualization",
        "simulation",
        "env",
    }
)
_ENVIRONMENT_DEPLOYMENT_OVERRIDE_FIELDS = _LAUNCH_DEFAULTS | frozenset(
    {
        "max_episodes",
        "num_envs",
        "arena_space",
        "visualization",
    }
)
_SCENE_SIMULATION_FIELDS = frozenset(
    {
        "light",
        "visual_object",
        "background",
        "rigid_object",
        "rigid_object_group",
        "rigid_constraint",
        "articulation",
        "usd_scene",
        "replay_surface",
        "replay",
        "cable_object",
        "fluid_object",
        "deformable_object",
        "deformable_attachment",
        "particle_seam_release",
        "particle_curve_drive",
        "mpm_metrics",
    }
)


def _mapping(
    value: object,
    *,
    path: str,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, object]:
    """Return one strict string-keyed mapping with an exact field set."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping.")
    if not all(type(key) is str for key in value):
        raise TypeError(f"{path} keys must be exact strings.")
    missing = sorted(required.difference(value))
    if missing:
        raise ValueError(f"{path} is missing required fields: {missing}.")
    unexpected = sorted(set(value).difference(required | optional))
    if unexpected:
        raise ValueError(f"{path} contains unsupported fields: {unexpected}.")
    return value


def _identifier(value: object, *, path: str) -> str:
    """Return one non-empty exact string without outer whitespace."""
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{path} must be a non-empty string without outer whitespace.")
    return value


def _component_path(
    value: object,
    *,
    base_dir: Path,
    path: str,
    sources: Mapping[Path, Mapping[str, object]] | None = None,
    category: str | None = None,
) -> Path:
    """Resolve one packaged, named, or owner-relative YAML component path."""
    selected = _identifier(value, path=path)
    if sources is not None:
        component_path = Path(os.path.abspath(base_dir / selected))
        if component_path not in sources:
            raise ValueError(f"{path} is absent from the supplied component snapshot.")
    elif category is not None:
        component_path = resolve_component_path(
            selected, category=category, base_dir=base_dir
        ).absolute()
    else:
        component_path = resolve_config_path(selected, base_dir=base_dir).absolute()
    if component_path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(f"{path} must be a YAML file: {component_path}.")
    if sources is None and not component_path.is_file():
        raise FileNotFoundError(f"{path} is not a file: {component_path}.")
    return component_path


def _owned_mapping(value: object, *, path: str) -> dict[str, object]:
    """Return an independently owned exact string-keyed mapping."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping.")
    if not all(type(key) is str for key in value):
        raise TypeError(f"{path} keys must be exact strings.")
    return deepcopy(dict(value))


def _owned_sequence(value: object, *, path: str) -> list[object]:
    """Return an independently owned non-string sequence."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence.")
    return deepcopy(list(value))


def _load_yaml_component(
    path: Path,
    *,
    field_name: str,
    sources: Mapping[Path, Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Load one YAML component mapping."""
    return _owned_mapping(
        load_config(path) if sources is None else sources[path], path=field_name
    )


def _resolve_local_resource_paths(value: object, *, base_dir: Path) -> None:
    """Resolve explicitly relative resource files from their declaring owner.

    Bare paths remain dataset registry identifiers. The ``./`` or ``../``
    prefix opts into owner-relative files without CWD-dependent probing.
    """
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "usd_scene" and isinstance(child, dict):
                source = child.get("source")
                if isinstance(source, dict) and isinstance(
                    source.get("file_path"), str
                ):
                    selected = Path(source["file_path"]).expanduser()
                    if not selected.is_absolute():
                        selected = base_dir / selected
                    source["file_path"] = str(selected.resolve())
            if key == "fluid_object" and isinstance(child, list):
                for fluid in child:
                    spawn = fluid.get("spawn", {})
                    path = spawn.get("file_path")
                    if isinstance(path, str) and not Path(path).is_absolute():
                        spawn["file_path"] = str((base_dir / path).resolve())
            if (
                key
                in {
                    "fpath",
                    "file_path",
                    "urdf_path",
                    "xml_path",
                    "trajectory",
                    "assembly_manifest",
                }
                and isinstance(child, str)
                and child.startswith(("./", "../"))
            ):
                selected = (base_dir / child).resolve()
                if not selected.is_file():
                    raise FileNotFoundError(selected)
                value[key] = str(selected)
            else:
                _resolve_local_resource_paths(child, base_dir=base_dir)
    elif isinstance(value, list):
        for child in value:
            _resolve_local_resource_paths(child, base_dir=base_dir)


def _resolve_environment_component(
    config: Mapping[str, object],
    *,
    base_dir: Path,
    selected_backend: str | None = None,
    sources: Mapping[Path, Mapping[str, object]] | None = None,
) -> tuple[dict[str, object], Path]:
    """Return the expanded declaration and the directory owning its env block.

    A deployment may use the compact ``environment.default/newton`` mapping;
    resolution still produces one concrete component before Gym decoding.
    """
    resolved = _owned_mapping(config, path="Gym deployment")
    declaration = _mapping(
        resolved.pop("environment"),
        path="environment",
        required=frozenset(),
        optional=frozenset({"component", "default", "newton", "variants"}),
    )
    if "component" in declaration:
        if any(key in declaration for key in ("default", "newton", "variants")):
            raise ValueError(
                "environment.component cannot be combined with backend variants"
            )
        component_value = declaration["component"]
        component_path_name = "environment.component"
    else:
        if "variants" in declaration and any(
            key in declaration for key in ("default", "newton")
        ):
            raise ValueError(
                "environment.variants cannot be combined with direct backend keys"
            )
        variants_value = declaration.get("variants", declaration)
        if not isinstance(variants_value, Mapping):
            raise TypeError("environment variants must be a mapping")
        variants = dict(variants_value)
        if any(key not in {"default", "newton"} for key in variants):
            raise ValueError(
                "environment variants may only define 'default' and 'newton'"
            )
        backend = selected_backend or "default"
        if backend not in variants:
            available = sorted(str(key) for key in variants)
            raise ValueError(
                f"environment does not define backend {backend!r}; "
                f"available variants: {available}"
            )
        component_value = variants[backend]
        component_path_name = f"environment.{backend}"
    if isinstance(component_value, Mapping):
        component_declaration = _mapping(
            component_value,
            path=component_path_name,
            required=frozenset({"component"}),
        )
        component_value = component_declaration["component"]
    component_path = _component_path(
        component_value,
        base_dir=base_dir,
        path=component_path_name,
        sources=sources,
    )
    component = _mapping(
        _load_yaml_component(
            component_path, field_name="environment component", sources=sources
        ),
        path="environment component",
        # A reusable scene may leave the complete task-specific env block to the
        # deployment. The duplicate-field check below still enforces a single owner.
        required=frozenset({"environment_id", "physics", "simulation"})
        | (set() if "env" in resolved else {"env"}),
        optional=_ENVIRONMENT_COMPONENT_FIELDS - {"physics", "simulation"},
    )
    _identifier(
        component["environment_id"],
        path="environment component.environment_id",
    )
    simulation = _mapping(
        component["simulation"],
        path="environment component.simulation",
        required=frozenset(),
        optional=_SCENE_SIMULATION_FIELDS,
    )
    environment_values = {
        key: deepcopy(value)
        for key, value in component.items()
        if key not in {"environment_id", "simulation"}
    }
    environment_values.update(deepcopy(dict(simulation)))
    _resolve_local_resource_paths(environment_values, base_dir=component_path.parent)

    deployment_physics_fields = sorted(
        {"physics", "physics_config"}.intersection(resolved)
    )
    if deployment_physics_fields:
        raise ValueError(
            "environment.component owns physics and physics_config; remove "
            f"{deployment_physics_fields} from the Gym deployment."
        )

    duplicate_fields = sorted(
        set(environment_values).intersection(resolved)
        - _ENVIRONMENT_DEPLOYMENT_OVERRIDE_FIELDS
    )
    if duplicate_fields:
        raise ValueError(
            "environment.component fields must not also appear in the Gym "
            "deployment: "
            f"{duplicate_fields}."
        )
    if "scene" in resolved:
        raise ValueError(
            "environment.component owns the physical scene; remove scene.component."
        )
    for field_name, value in environment_values.items():
        if field_name not in resolved:
            resolved[field_name] = value
    owner = component_path.parent if "env" in component else base_dir
    return resolved, owner.absolute()


def _override_drive_properties(simulation: dict[str, object], value: object) -> None:
    """Replace existing gains and merge named actuator and passive-damping rules."""
    overrides = _mapping(
        value,
        path="embodiment.overrides.joint_drive_props",
        required=frozenset(),
        optional=_DRIVE_GAIN_OVERRIDE_FIELDS | _DRIVE_RULE_OVERRIDE_FIELDS,
    )
    drives = simulation.get("joint_drive_props")
    if isinstance(drives, Mapping):
        # YAML aliases may share one mapping between gains; rebind owned copies.
        drives = dict(drives)
        simulation["joint_drive_props"] = drives
    for field_name, entries in overrides.items():
        path = f"embodiment.overrides.joint_drive_props.{field_name}"
        replacements = _owned_mapping(entries, path=path)
        existing = drives.get(field_name) if isinstance(drives, dict) else None
        if not isinstance(existing, Mapping) or not replacements:
            raise ValueError(
                f"{path} requires nonempty rules and a named component mapping."
            )
        existing = dict(existing)
        drives[field_name] = existing
        if field_name == "target_mode":
            from embodichain.lab.sim.cfg.articulation import (
                _normalize_joint_target_mode,
            )

            existing.update(
                (name, _normalize_joint_target_mode(mode))
                for name, mode in replacements.items()
            )
            continue
        for name, gain in replacements.items():
            if field_name in _DRIVE_GAIN_OVERRIDE_FIELDS and name not in existing:
                raise ValueError(f"{path} names no existing entry {name!r}.")
            if (
                isinstance(gain, bool)
                or not isinstance(gain, (int, float))
                or not math.isfinite(gain)
                or gain < 0
            ):
                raise ValueError(f"{path}.{name} must be finite and nonnegative.")
            existing[name] = float(gain)


def _override_gripper_commands(grippers: object, value: object) -> dict[str, object]:
    """Return gripper declarations with replaced open or grasp commands."""
    overrides = _owned_mapping(value, path="embodiment.overrides.grippers")
    if not isinstance(grippers, Mapping):
        raise ValueError("embodiment.overrides.grippers requires component grippers.")
    declarations = _owned_mapping(grippers, path="embodiment component.grippers")
    for instance, entry in overrides.items():
        path = f"embodiment.overrides.grippers.{instance}"
        if instance not in declarations:
            raise ValueError(f"{path} names no existing gripper instance.")
        commands = _mapping(
            _mapping(entry, path=path, required=frozenset({"commands"}))["commands"],
            path=f"{path}.commands",
            required=frozenset(),
            optional=_GRIPPER_COMMAND_OVERRIDE_NAMES,
        )
        if not commands:
            raise ValueError(f"{path}.commands must replace open or grasp.")
        declaration = declarations[instance]
        if not isinstance(declaration, dict):
            raise TypeError(
                f"embodiment component.grippers.{instance} must be a mapping."
            )
        merged = dict(declaration.get("commands", {}))
        merged.update(deepcopy(dict(commands)))
        declaration["commands"] = merged
    return declarations


def _resolve_embodiment_component(
    value: object,
    *,
    base_dir: Path,
    sources: Mapping[Path, Mapping[str, object]] | None = None,
    scene_anchors: Mapping[str, object] | None = None,
) -> tuple[dict[str, object], list[object], dict[str, object] | None]:
    """Resolve robot, sensors, and an optional Task Program skill profile."""
    if isinstance(value, str):
        declaration: Mapping[str, object] = {"component": value}
        component_field = "embodiment"
    else:
        declaration = _mapping(
            value,
            path="embodiment",
            required=frozenset({"component"}),
            optional=frozenset({"overrides", "camera_overrides", "anchor"}),
        )
        component_field = "embodiment.component"
    component_path = _component_path(
        declaration["component"],
        base_dir=base_dir,
        path=component_field,
        sources=sources,
        category="embodiments",
    )
    component = _mapping(
        _load_yaml_component(
            component_path, field_name="embodiment component", sources=sources
        ),
        path="embodiment component",
        required=frozenset({"embodiment_id", "simulation", "sensor"}),
        optional=frozenset({"skill_profile", "grippers"}),
    )
    _identifier(component["embodiment_id"], path="embodiment component.embodiment_id")
    simulation = _owned_mapping(
        component["simulation"],
        path="embodiment component.simulation",
    )
    sensors = _owned_sequence(
        component["sensor"],
        path="embodiment component.sensor",
    )
    overrides = _mapping(
        declaration.get("overrides", {}),
        path="embodiment.overrides",
        required=frozenset(),
        optional=_EMBODIMENT_OVERRIDE_FIELDS | _EMBODIMENT_CALIBRATION_FIELDS,
    )
    simulation.update(
        {
            key: deepcopy(value)
            for key, value in overrides.items()
            if key in _EMBODIMENT_OVERRIDE_FIELDS
        }
    )
    if "init_pos" in overrides or "init_rot" in overrides:
        simulation.pop("init_local_pose", None)
    if "anchor" in declaration:
        anchor_name = _identifier(declaration["anchor"], path="embodiment.anchor")
        if "init_pos" in overrides or "init_rot" in overrides:
            raise ValueError(
                "embodiment.anchor cannot be combined with overrides.init_pos or "
                "overrides.init_rot."
            )
        if not scene_anchors or anchor_name not in scene_anchors:
            available = sorted(scene_anchors or ())
            raise ValueError(
                f"embodiment.anchor {anchor_name!r} was not found in the selected "
                f"scene anchors (available: {available})."
            )
        anchor_obj = scene_anchors[anchor_name]
        simulation.pop("init_local_pose", None)
        simulation["init_pos"] = list(anchor_obj.pos)
        simulation["init_rot"] = list(anchor_obj.to_euler_xyz_deg())
    if "urdf_attachments" in overrides:
        attachments = _owned_sequence(
            overrides["urdf_attachments"], path="embodiment.overrides.urdf_attachments"
        )
        for item in attachments:
            path = _identifier(item["file_path"], path="URDF attachment file_path")
            if path.startswith("./"):
                item["file_path"] = str((base_dir / path).resolve())
        simulation["urdf_attachments"] = [
            *simulation.get("urdf_attachments", []),
            *attachments,
        ]
    if "root_props" in overrides:
        root = _mapping(
            overrides["root_props"],
            path="embodiment.overrides.root_props",
            required=frozenset({"newton_mimic_stabilizer"}),
            optional=frozenset(),
        )
        if type(root["newton_mimic_stabilizer"]) is not bool:
            raise ValueError("newton_mimic_stabilizer must be a boolean")
        simulation["root_props"] = {**simulation.get("root_props", {}), **root}
    if "joint_drive_props" in overrides:
        _override_drive_properties(simulation, overrides["joint_drive_props"])
    if "link_attrs" in overrides:
        path = "embodiment.overrides.link_attrs"
        groups = _owned_mapping(overrides["link_attrs"], path=path)
        existing = simulation.get("link_attrs")
        if existing is None:
            existing = {}
        existing = _owned_mapping(
            existing, path="embodiment component.simulation.link_attrs"
        )
        conflicts = sorted(existing.keys() & groups.keys())
        if conflicts:
            raise ValueError(f"{path} repeats component link groups {conflicts}.")
        for name, group in groups.items():
            _mapping(
                group,
                path=f"{path}.{name}",
                required=frozenset({"link_names_expr"}),
                optional=frozenset({"attrs"}),
            )
        simulation["link_attrs"] = {**existing, **groups}
    grippers = component.get("grippers")
    if "grippers" in overrides:
        grippers = _override_gripper_commands(grippers, overrides["grippers"])
    _apply_camera_overrides(
        declaration.get("camera_overrides", {}), simulation=simulation, sensors=sensors
    )
    _resolve_local_resource_paths(simulation, base_dir=component_path.parent)
    _resolve_local_resource_paths(sensors, base_dir=component_path.parent)
    skill_profile = None
    if "skill_profile" in component:
        skill_profile = _owned_mapping(
            component["skill_profile"],
            path="embodiment component.skill_profile",
        )
    # Presence, not value, selects expansion, so an explicit null is rejected.
    if "grippers" in component:
        from embodichain.lab.gym.utils._gripper_composition import _expand_grippers

        # Expansion validates complete native-joint commands within hand limits.
        _expand_grippers(simulation, skill_profile, grippers)
    return simulation, sensors, skill_profile


def _camera_vector(value: object, *, size: int, path: str) -> tuple[float, ...]:
    """Validate finite calibration numbers without coercing strings or booleans."""
    if (
        not isinstance(value, (list, tuple))
        or len(value) != size
        or any(
            isinstance(item, bool)
            or not isinstance(item, Real)
            or not math.isfinite(item)
            for item in value
        )
    ):
        raise ValueError(f"{path} must contain {size} finite numbers.")
    return tuple(float(item) for item in value)


def _override_camera_calibration(
    sensor: dict[str, object], patch: object, *, path: str
) -> None:
    """Apply closed calibration fields while retaining the camera's ownership."""
    patch = _mapping(
        patch,
        path=path,
        required=frozenset(),
        optional=frozenset({"intrinsics", "extrinsics"}),
    )
    if not patch:
        raise ValueError(f"{path} must override intrinsics or extrinsics.")
    if "intrinsics" in patch:
        intrinsics = _camera_vector(
            patch["intrinsics"], size=4, path=f"{path}.intrinsics"
        )
        if min(intrinsics[:2]) <= 0:
            raise ValueError(f"{path}.intrinsics focal lengths must be positive.")
        sensor["intrinsics"] = deepcopy(patch["intrinsics"])
    if "extrinsics" not in patch:
        return

    pose_fields = frozenset({"pos", "quat"})
    look_at_fields = frozenset({"eye", "target", "up"})
    authored = _mapping(
        patch["extrinsics"],
        path=f"{path}.extrinsics",
        required=frozenset(),
        optional=pose_fields | look_at_fields,
    )
    if not authored or (
        pose_fields.intersection(authored) and look_at_fields.intersection(authored)
    ):
        raise ValueError(
            f"{path}.extrinsics must use either pos/quat or eye/target/up."
        )
    effective = dict(
        _mapping(
            sensor.get("extrinsics", {}),
            path=f"{path} base extrinsics",
            required=frozenset(),
            optional=pose_fields | look_at_fields | {"parent"},
        )
    )
    use_look_at = bool(look_at_fields.intersection(authored))
    was_look_at = effective.get("eye") is not None
    if use_look_at != was_look_at:
        required = {"eye", "target"} if use_look_at else {"pos", "quat"}
        if not required.issubset(authored):
            raise ValueError(
                f"{path}.extrinsics changing representation requires {sorted(required)}."
            )
    for field in pose_fields if use_look_at else look_at_fields:
        effective.pop(field, None)
    effective.update(deepcopy(dict(authored)))
    if use_look_at:
        eye = _camera_vector(
            effective.get("eye"), size=3, path=f"{path}.extrinsics.eye"
        )
        target = _camera_vector(
            effective.get("target"), size=3, path=f"{path}.extrinsics.target"
        )
        up_value = effective.get("up")
        if up_value is None and "up" not in authored:
            up_value = (0, 0, 1)  # CameraCfg's nullable default.
        up = _camera_vector(up_value, size=3, path=f"{path}.extrinsics.up")
        direction = tuple(b - a for a, b in zip(eye, target))
        length, up_length = math.hypot(*direction), math.hypot(*up)
        if (
            not math.isfinite(length)
            or not math.isfinite(up_length)
            or min(length, up_length) == 0
        ):
            raise ValueError(
                f"{path}.extrinsics requires distinct eye/target and nonzero up."
            )
        forward = tuple(value / length for value in direction)
        unit_up = tuple(value / up_length for value in up)
        cross = (
            forward[1] * unit_up[2] - forward[2] * unit_up[1],
            forward[2] * unit_up[0] - forward[0] * unit_up[2],
            forward[0] * unit_up[1] - forward[1] * unit_up[0],
        )
        if math.hypot(*cross) <= 1e-8:
            raise ValueError(
                f"{path}.extrinsics up must not be parallel to the viewing direction."
            )
    else:
        _camera_vector(
            effective.get("pos", (0, 0, 0)), size=3, path=f"{path}.extrinsics.pos"
        )
        quat = _camera_vector(
            effective.get("quat", (0, 0, 0, 1)), size=4, path=f"{path}.extrinsics.quat"
        )
        if not math.isclose(math.hypot(*quat), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"{path}.extrinsics.quat must be a unit XYZW quaternion.")
    sensor["extrinsics"] = effective


def _apply_camera_overrides(
    value: object, *, simulation: dict[str, object], sensors: list[object]
) -> None:
    """Override explicitly declared ordinary cameras, preserving the sensor suite."""
    if not isinstance(value, Mapping):
        raise TypeError("embodiment.camera_overrides must be a UID-keyed mapping.")
    if not value:
        return
    declared: dict[str, dict[str, object]] = {}
    mounted = simulation.get("sensors", [])
    if not isinstance(mounted, (list, tuple)):
        raise TypeError("embodiment component.simulation.sensors must be a sequence.")
    for sensor in [*sensors, *mounted]:
        if not isinstance(sensor, dict):
            raise TypeError("Embodiment sensor declarations must be mappings.")
        uid = sensor.get("uid")
        if uid is None:
            continue
        uid = _identifier(uid, path="embodiment sensor.uid")
        if uid in declared:
            raise ValueError(f"Duplicate sensor uid {uid!r} in embodiment component.")
        declared[uid] = sensor
    for uid, patch in value.items():
        uid = _identifier(uid, path="embodiment.camera_overrides UID")
        path = f"embodiment.camera_overrides.{uid}"
        if uid not in declared:
            raise ValueError(
                f"{path} must name a camera explicitly declared in the component's "
                "sensor or simulation.sensors list."
            )
        sensor = declared[uid]
        if sensor.get("sensor_type") != "Camera":
            raise ValueError(f"{path} targets an ordinary Camera declaration only.")
        _override_camera_calibration(sensor, patch, path=path)


def _resolve_scene_component(
    value: object,
    *,
    base_dir: Path,
    sources: Mapping[Path, Mapping[str, object]] | None = None,
    physics_backend: str = "default",
    num_envs: int = 1,
) -> tuple[dict[str, object], Mapping[str, object] | None, bool, bool | None]:
    """Resolve physical scene simulation fields from ``scene.component`` or ``scene.id``.

    Returns:
        ``(simulation_dict, anchors_map, is_registered_scene, default_ground_plane)``
    """
    if not isinstance(value, Mapping):
        raise TypeError("scene must be a mapping.")
    has_component = "component" in value
    has_id = "id" in value
    if has_component == has_id:
        raise ValueError("scene must declare exactly one of 'component' or 'id'.")
    if has_id:
        declaration = _mapping(
            value,
            path="scene",
            required=frozenset({"id"}),
            optional=frozenset(
                {
                    "params",
                    "seed",
                    "include_presentation",
                    "presentation_pack",
                    "exclude_uids",
                    "entity_overrides",
                    "offline",
                    "data_root",
                }
            ),
        )
        scene_id = _identifier(declaration["id"], path="scene.id")
        from embodichain.lab.sim.scene.gym_adapter import resolve_scene_for_gym

        resolved_scene = resolve_scene_for_gym(
            scene_id,
            physics_backend=physics_backend,
            seed=declaration.get("seed"),
            params=declaration.get("params"),
            include_presentation=bool(declaration.get("include_presentation", False)),
            presentation_pack=declaration.get("presentation_pack"),
            exclude_uids=tuple(declaration.get("exclude_uids") or ()),
            entity_overrides=declaration.get("entity_overrides"),
            data_root=(
                None
                if declaration.get("data_root") is None
                else Path(str(declaration["data_root"]))
            ),
            offline=bool(declaration.get("offline", False)),
            num_envs=num_envs,
        )
        return (
            deepcopy(dict(resolved_scene.simulation)),
            resolved_scene.anchors,
            True,
            resolved_scene.enable_ground_plane,
        )

    declaration = _mapping(
        value,
        path="scene",
        required=frozenset({"component"}),
    )
    component_path = _component_path(
        declaration["component"],
        base_dir=base_dir,
        path="scene.component",
        sources=sources,
    )
    component = _mapping(
        _load_yaml_component(
            component_path, field_name="scene component", sources=sources
        ),
        path="scene component",
        required=frozenset({"scene_id", "simulation"}),
    )
    _identifier(component["scene_id"], path="scene component.scene_id")
    simulation = _mapping(
        component["simulation"],
        path="scene component.simulation",
        required=frozenset(),
        optional=_SCENE_SIMULATION_FIELDS,
    )
    resolved = deepcopy(dict(simulation))
    _resolve_local_resource_paths(resolved, base_dir=component_path.parent)
    return resolved, None, False, None


def _physical_scene_uids(
    simulation: Mapping[str, object],
    *,
    field_names: tuple[str, ...],
) -> frozenset[str]:
    """Collect exact native entity IDs from selected physical scene fields."""
    identifiers: set[str] = set()
    for field_name in field_names:
        values = simulation.get(field_name, ())
        for index, value in enumerate(
            _owned_sequence(values, path=f"physical environment.{field_name}")
        ):
            entity = _owned_mapping(
                value,
                path=f"physical environment.{field_name}[{index}]",
            )
            identifiers.add(
                _identifier(
                    entity.get("uid"),
                    path=f"physical environment.{field_name}[{index}].uid",
                )
            )
    return frozenset(identifiers)


def _validate_scene_binding_targets(
    binding: Mapping[str, object],
    *,
    simulation: Mapping[str, object],
    usd_scene_inventory: Mapping[str, object] | None = None,
) -> None:
    """Fail before runtime when semantic roots select absent native entities."""
    physical_ids = {
        "cables": _physical_scene_uids(simulation, field_names=("cable_object",)),
        "rigid_objects": _physical_scene_uids(
            simulation,
            field_names=("background", "rigid_object"),
        ),
        "articulations": _physical_scene_uids(
            simulation,
            field_names=("articulation",),
        ),
        "rigidized_articulations": _physical_scene_uids(
            simulation,
            field_names=("articulation",),
        ),
    }
    if "usd_scene" in simulation:
        if usd_scene_inventory is None:
            raise ValueError(
                "USD scene binding validation requires its preflight inventory."
            )
        for binding_field, kind in (
            ("cables", "cable"),
            ("rigid_objects", "rigid_object"),
            ("articulations", "articulation"),
            ("rigidized_articulations", "articulation"),
        ):
            imported = {
                usd_scene_inventory["resource_uids"][path]
                for path, resource_kind in usd_scene_inventory["resource_types"].items()
                if resource_kind == kind
            }
            physical_ids[binding_field] |= imported
    for binding_field, available in physical_ids.items():
        values = binding.get(binding_field, ())
        for index, value in enumerate(
            _owned_sequence(values, path=f"scene binding.{binding_field}")
        ):
            entity = _owned_mapping(
                value,
                path=f"scene binding.{binding_field}[{index}]",
            )
            entity_id = _identifier(
                entity.get("entity_id"),
                path=f"scene binding.{binding_field}[{index}].entity_id",
            )
            simulation_uid = _identifier(
                entity.get("simulation_uid", entity_id),
                path=f"scene binding.{binding_field}[{index}].simulation_uid",
            )
            if simulation_uid not in available:
                raise ValueError(
                    f"scene binding {binding_field}[{index}] selects simulation UID "
                    f"{simulation_uid!r}, which is not declared by the physical "
                    "environment."
                )
            if (
                usd_scene_inventory is not None
                and simulation_uid in usd_scene_inventory["resource_uids"].values()
            ):
                if simulation_uid not in usd_scene_inventory["explicit_uids"]:
                    raise ValueError(
                        f"Task-bound USD UID {simulation_uid!r} requires an explicit asset_cfgs UID."
                    )

    if usd_scene_inventory is not None:
        articulation_ids = {
            item["entity_id"]: item.get("simulation_uid", item["entity_id"])
            for field in ("articulations", "rigidized_articulations")
            for item in binding.get(field, ())
        }
        imported_links = {
            usd_scene_inventory["resource_uids"][key]: usd_scene_inventory["links"][
                path
            ]
            for key, path in usd_scene_inventory["resource_source_paths"].items()
            if path in usd_scene_inventory["links"]
        }
        for item in binding.get("links", ()):
            uid = articulation_ids.get(item["articulation_id"])
            if (
                uid in imported_links
                and item["native_link_name"] not in imported_links[uid]
            ):
                raise ValueError(
                    f"USD articulation {uid!r} has no native link {item['native_link_name']!r}."
                )


def _validate_task_modes(
    config: Mapping[str, object], *, program_override: bool = False
) -> None:
    """Validate deployment mode declarations before loading assets."""
    program = config.get("task_program")
    policy = isinstance(program, Mapping) and program.get("execution") == "policy"
    if policy and "rl_task" not in config:
        raise ValueError("Policy Task Program declarations require rl_task.")
    if (
        "rl_task" in config
        and ("task_program" in config or program_override)
        and not policy
    ):
        raise ValueError("rl_task and task_program cannot share one deployment.")

    removed_task_program_fields = sorted(
        field
        for field in (
            "task_program_dir",
            "task_program_path",
            "task_program_integration_path",
        )
        if field in config
    )
    if removed_task_program_fields:
        raise ValueError(
            f"Removed Task Program fields {removed_task_program_fields}; "
            "use the task_program component mapping instead."
        )


def _resolve_gym_components(
    config: Mapping[str, object],
    *,
    base_dir: str | Path,
    component_sources: Mapping[str, Mapping[str, object]] | None = None,
) -> _ResolvedGymComponents:
    """Expand optional environment, embodiment, and scene selectors."""
    resolved = _owned_mapping(config, path="Gym config")
    selected_base_dir = Path(base_dir).expanduser()
    sources = None
    if component_sources is not None:
        if not isinstance(component_sources, Mapping):
            raise TypeError("component_sources must be a mapping or None.")
        sources = {}
        for name, declaration in component_sources.items():
            selected = _identifier(name, path="component_sources key")
            source_path = Path(os.path.abspath(selected_base_dir / selected))
            if source_path in sources:
                raise ValueError(
                    "Component snapshot contains duplicate resolved paths."
                )
            sources[source_path] = _owned_mapping(
                declaration, path=f"component_sources.{name}"
            )
    _resolve_local_resource_paths(resolved, base_dir=selected_base_dir)

    if "task" in resolved:
        raise ValueError(
            "task.component has been removed; use environment.component and "
            "declare task_program in the runnable task deployment."
        )
    environment_selected = "environment" in resolved
    env_owner_dir = selected_base_dir.absolute()
    if environment_selected:
        resolved, env_owner_dir = _resolve_environment_component(
            resolved,
            base_dir=selected_base_dir,
            sources=sources,
        )

    scene_component_selected = "scene" in resolved
    scene_config = None
    scene_anchors: Mapping[str, object] | None = None
    if scene_component_selected:
        raw_num_envs = resolved.get("num_envs", 1)
        if (
            isinstance(raw_num_envs, bool)
            or not isinstance(raw_num_envs, int)
            or raw_num_envs <= 0
        ):
            raise ValueError("num_envs must be a positive integer.")
        (
            scene_config,
            scene_anchors,
            is_registered_scene,
            scene_ground_plane,
        ) = _resolve_scene_component(
            resolved.pop("scene"),
            base_dir=selected_base_dir,
            sources=sources,
            physics_backend=str(resolved.get("physics", "default")),
            num_envs=raw_num_envs,
        )
        if not is_registered_scene:
            duplicate_fields = sorted(set(scene_config).intersection(resolved))
            if duplicate_fields:
                raise ValueError(
                    "scene.component fields must not also appear in the Gym config: "
                    f"{duplicate_fields}."
                )
            resolved.update(scene_config)
        else:
            list_merge_fields = frozenset(
                {"background", "rigid_object", "articulation", "visual_object"}
            )
            for field_name, scene_val in scene_config.items():
                if field_name not in resolved:
                    resolved[field_name] = scene_val
                    continue
                if (
                    field_name in list_merge_fields
                    and isinstance(scene_val, list)
                    and isinstance(resolved[field_name], list)
                ):
                    base_uids = {
                        item.get("uid")
                        for item in scene_val
                        if isinstance(item, Mapping) and item.get("uid")
                    }
                    extra_uids = {
                        item.get("uid")
                        for item in resolved[field_name]
                        if isinstance(item, Mapping) and item.get("uid")
                    }
                    overlap = sorted(base_uids & extra_uids)
                    if overlap:
                        raise ValueError(
                            f"Gym config {field_name} duplicates scene entity UIDs "
                            f"{overlap}; use scene.entity_overrides or scene.exclude_uids."
                        )
                    resolved[field_name] = [*scene_val, *resolved[field_name]]
                else:
                    raise ValueError(
                        f"scene.id field {field_name!r} conflicts with top-level Gym config."
                    )
            if "enable_ground_plane" not in resolved and scene_ground_plane is not None:
                resolved["enable_ground_plane"] = scene_ground_plane
            scene_config = {
                field_name: deepcopy(resolved[field_name])
                for field_name in _SCENE_SIMULATION_FIELDS
                if field_name in resolved
            }
        # background and rigid_object share add_rigid_object() UID namespace.
        seen_rigid_uids: dict[str, str] = {}
        for section in ("background", "rigid_object"):
            items = resolved.get(section)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                uid = item.get("uid")
                if not uid:
                    continue
                uid_str = str(uid)
                prev_section = seen_rigid_uids.get(uid_str)
                if prev_section is not None:
                    raise ValueError(
                        f"Gym config {section} duplicates rigid entity UID "
                        f"{uid_str!r} already declared in {prev_section}; "
                        "use scene.entity_overrides or scene.exclude_uids."
                    )
                seen_rigid_uids[uid_str] = section
    elif environment_selected or any(
        field_name in resolved for field_name in _SCENE_SIMULATION_FIELDS
    ):
        scene_config = {
            field_name: deepcopy(resolved[field_name])
            for field_name in _SCENE_SIMULATION_FIELDS
            if field_name in resolved
        }

    embodiment_selected = "embodiment" in resolved
    embodiment_skill_profile = None
    if embodiment_selected:
        duplicate_fields = sorted(
            field for field in ("robot", "sensor") if field in resolved
        )
        if duplicate_fields:
            raise ValueError(
                "embodiment.component owns robot and sensor configuration; "
                f"remove top-level fields {duplicate_fields}."
            )
        robot, sensors, embodiment_skill_profile = _resolve_embodiment_component(
            resolved.pop("embodiment"),
            base_dir=selected_base_dir,
            sources=sources,
            scene_anchors=scene_anchors,
        )
        resolved["robot"] = robot
        resolved["sensor"] = sensors

    usd_scene_inventory = None
    if scene_config is not None and "usd_scene" in scene_config:
        from embodichain.lab.sim.cfg import RobotPresetCfg, UsdImportCfg
        from embodichain.lab.sim.spawn._usd_scene import _inspect_usd_scene
        from .gym_utils import _physics_cfg_from_dict, _robot_cfg_from_dict

        physics_backend = resolved.get("physics", "default")
        physics_cfg = _physics_cfg_from_dict(
            physics_backend, resolved.get("physics_config", {})
        )

        reserved = set()
        if resolved.get("enable_ground_plane", False):
            reserved.add("default_plane")
        for field in (
            "background",
            "rigid_object",
            "articulation",
            "visual_object",
            "rigid_object_group",
            "cable_object",
            "fluid_object",
            "deformable_object",
            "deformable_attachment",
        ):
            for item in resolved.get(field, ()):
                if item.get("uid"):
                    reserved.add(item["uid"])
                for member in item.get("rigid_objects", {}).values():
                    if member.get("uid"):
                        reserved.add(member["uid"])
        robot = resolved.get("robot", {})
        if robot:
            selected_robot = _robot_cfg_from_dict(robot)
            if isinstance(selected_robot, RobotPresetCfg):
                selected_robot = selected_robot.resolve(physics_cfg)
            reserved.add(selected_robot.uid or "robot")
            robot = selected_robot.to_dict()
        sensors = (
            (*resolved.get("sensor", ()), *robot.get("sensors", ()))
            if resolved.get("enable_sensor", True)
            else ()
        )
        for item in (*sensors, *resolved.get("light", {}).get("direct", ())):
            if item.get("uid"):
                reserved.add(item["uid"])
        usd_scene_inventory = _inspect_usd_scene(
            UsdImportCfg.from_dict(scene_config["usd_scene"]),
            reserved_uids=tuple(reserved),
            physics_backend=physics_backend,
            physics_cfg=physics_cfg,
            device=resolved.get("device") or str(physics_cfg.device),
            gravity=physics_cfg.gravity,
        )

    evaluation = None
    if "evaluation" in resolved:
        if "task_program" not in resolved:
            raise ValueError("evaluation.component requires a configured Task Program.")
        selection = _mapping(
            resolved.pop("evaluation"),
            path="evaluation",
            required=frozenset({"component"}),
        )
        path = _component_path(
            selection["component"],
            base_dir=selected_base_dir,
            path="evaluation.component",
            sources=sources,
        )
        evaluation = _load_yaml_component(
            path, field_name="evaluation component", sources=sources
        )

    return _ResolvedGymComponents(
        config=resolved,
        env_owner_dir=env_owner_dir,
        embodiment_selected=embodiment_selected,
        scene_selected=environment_selected
        or scene_component_selected
        or scene_config is not None,
        embodiment_skill_profile=embodiment_skill_profile,
        scene_config=scene_config,
        usd_scene_inventory=usd_scene_inventory,
        evaluation=evaluation,
    )
