# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Adapter bridging registered ``embodichain.scenes`` into Gym ``EnvCfg`` dicts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from embodichain.scene_registry import (
    SceneAnchorSpec,
    SceneRegionSpec,
    SceneSpec,
    check_scene_compatibility,
    get_scene_spec,
)

from .provider import (
    SceneBuildOptions,
    SceneTerrainData,
    apply_scene_entity_filters,
    resolve_scene_provider,
)

__all__ = ["ResolvedGymScene", "resolve_scene_for_gym"]


@dataclass(frozen=True)
class ResolvedGymScene:
    """Expanded Gym-compatible scene payload derived from a registered scene."""

    scene_id: str
    simulation: Mapping[str, Any]
    anchors: Mapping[str, SceneAnchorSpec] = field(default_factory=dict)
    regions: Mapping[str, SceneRegionSpec] = field(default_factory=dict)
    terrain_data: SceneTerrainData | None = None
    recipe: Any | None = None
    enable_ground_plane: bool = False
    fingerprint: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _cfg_or_mapping_to_dict(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    if isinstance(value, Mapping):
        return deepcopy(dict(value))
    raise TypeError(
        f"Expected a config object with to_dict() or a mapping, got {type(value)!r}."
    )


def _shape_to_gym_dict(shape: Any) -> dict[str, Any]:
    """Serialize a :class:`ShapeCfg` into a Gym-compatible dictionary."""
    if isinstance(shape, Mapping):
        return deepcopy(dict(shape))
    from embodichain.lab.sim.shapes import CubeCfg, CylinderCfg, MeshCfg, SphereCfg

    out: dict[str, Any]
    if isinstance(shape, CubeCfg):
        out = {"shape_type": "Cube", "size": [float(v) for v in shape.size]}
    elif isinstance(shape, SphereCfg):
        out = {"shape_type": "Sphere", "radius": float(shape.radius)}
    elif isinstance(shape, CylinderCfg):
        out = {
            "shape_type": "Cylinder",
            "radius": float(shape.radius),
            "half_height": float(shape.half_height),
            "axis": str(getattr(shape, "axis", "Z")),
        }
    elif isinstance(shape, MeshCfg):
        out = {"shape_type": "Mesh"}
        if shape.fpath:
            out["fpath"] = str(shape.fpath)
        if shape.vertices is not None and shape.triangles is not None:
            out["vertices"] = shape.vertices
            out["triangles"] = shape.triangles
        if shape.collision is not None:
            out["collision"] = (
                _cfg_or_mapping_to_dict(shape.collision)
                if hasattr(shape.collision, "to_dict")
                or isinstance(shape.collision, Mapping)
                else {
                    "approximation": getattr(
                        shape.collision, "approximation", "convex_hull"
                    )
                }
            )
    elif hasattr(shape, "to_dict"):
        out = dict(shape.to_dict())
    else:
        raise TypeError(
            f"Unsupported scene shape config for Gym export: {type(shape)!r}"
        )
    vis_mat = getattr(shape, "visual_material", None)
    if vis_mat is not None and "visual_material" not in out:
        out["visual_material"] = _cfg_or_mapping_to_dict(vis_mat)
    return out


def _rigid_to_gym_dict(cfg: Any) -> dict[str, Any]:
    import numpy as np

    out: dict[str, Any] = {
        "uid": str(cfg.uid),
        "body_type": str(cfg.body_type or "dynamic"),
        "init_pos": [float(v) for v in cfg.init_pos],
        "init_rot": [float(v) for v in cfg.init_rot],
    }
    if getattr(cfg, "init_local_pose", None) is not None:
        out["init_local_pose"] = np.asarray(
            cfg.init_local_pose, dtype=np.float64
        ).tolist()
    if getattr(cfg, "render_enabled", True) is False:
        out["render_enabled"] = False
    if getattr(cfg, "source_pose_mode", "auto") != "auto":
        out["source_pose_mode"] = str(cfg.source_pose_mode)
    if getattr(cfg, "asset_physics_mode", "preserve") != "preserve":
        out["asset_physics_mode"] = str(cfg.asset_physics_mode)
    if cfg.shape is not None:
        out["shape"] = _shape_to_gym_dict(cfg.shape)
    if cfg.body_scale is not None:
        out["body_scale"] = [float(v) for v in cfg.body_scale]
    attrs_dict = _cfg_or_mapping_to_dict(getattr(cfg, "attrs", None))
    if attrs_dict:
        out["attrs"] = attrs_dict
    if cfg.visuals:
        visuals_out = []
        for elem in cfg.visuals:
            rep = elem.representation
            visuals_out.append(
                {
                    "id": str(elem.id),
                    "representation": _shape_to_gym_dict(rep),
                    "scale": float(elem.scale),
                    "visible": bool(elem.visible),
                }
            )
        out["visuals"] = visuals_out
    return out


def _articulation_to_gym_dict(cfg: Any) -> dict[str, Any]:
    import numpy as np

    out: dict[str, Any] = {
        "uid": str(cfg.uid),
        "init_pos": [float(v) for v in cfg.init_pos],
        "init_rot": [float(v) for v in cfg.init_rot],
        "asset_physics_mode": str(getattr(cfg, "asset_physics_mode", "overlay")),
    }
    if getattr(cfg, "source", None) is not None:
        out["source"] = (
            _cfg_or_mapping_to_dict(cfg.source)
            if hasattr(cfg.source, "to_dict") or isinstance(cfg.source, Mapping)
            else {"file_path": str(cfg.source.file_path)}
        )
    elif getattr(cfg, "fpath", None) is not None:
        out["fpath"] = str(cfg.fpath)
    if getattr(cfg, "init_local_pose", None) is not None:
        out["init_local_pose"] = np.asarray(
            cfg.init_local_pose, dtype=np.float64
        ).tolist()
    if getattr(cfg, "body_scale", None) is not None:
        out["body_scale"] = [float(v) for v in cfg.body_scale]
    if getattr(cfg, "init_qpos", None) is not None:
        out["init_qpos"] = [float(v) for v in cfg.init_qpos]
    if getattr(cfg, "init_qpos_joint_names", None) is not None:
        out["init_qpos_joint_names"] = [str(name) for name in cfg.init_qpos_joint_names]
    if getattr(cfg, "qpos_limits", None) is not None:
        limits = cfg.qpos_limits
        if isinstance(limits, Mapping):
            out["qpos_limits"] = {
                str(k): [float(x) for x in v] for k, v in limits.items()
            }
        else:
            out["qpos_limits"] = np.asarray(limits, dtype=np.float64).tolist()
    rp_dict = _cfg_or_mapping_to_dict(getattr(cfg, "root_props", None))
    if rp_dict is not None:
        out["root_props"] = rp_dict
    jdp_dict = _cfg_or_mapping_to_dict(getattr(cfg, "joint_drive_props", None))
    if jdp_dict is not None:
        out["joint_drive_props"] = jdp_dict
    attrs_dict = _cfg_or_mapping_to_dict(getattr(cfg, "attrs", None))
    if attrs_dict:
        out["attrs"] = attrs_dict
    if getattr(cfg, "link_attrs", None):
        out["link_attrs"] = {
            str(name): _cfg_or_mapping_to_dict(item)
            for name, item in cfg.link_attrs.items()
        }
    if getattr(cfg, "source_pose_mode", "auto") != "auto":
        out["source_pose_mode"] = str(cfg.source_pose_mode)
    if getattr(cfg, "urdf_read_inertia", True) is False:
        out["urdf_read_inertia"] = False
    if getattr(cfg, "build_pk_chain", True) is False:
        out["build_pk_chain"] = False
    if getattr(cfg, "compute_uv", False):
        out["compute_uv"] = True
    return out


def _visual_to_gym_dict(cfg: Any) -> dict[str, Any]:
    import numpy as np

    out: dict[str, Any] = {
        "uid": str(cfg.uid),
        "init_pos": [float(v) for v in cfg.init_pos],
        "init_rot": [float(v) for v in cfg.init_rot],
    }
    if getattr(cfg, "init_local_pose", None) is not None:
        out["init_local_pose"] = np.asarray(
            cfg.init_local_pose, dtype=np.float64
        ).tolist()
    if getattr(cfg, "source_pose_mode", "auto") != "auto":
        out["source_pose_mode"] = str(cfg.source_pose_mode)
    if cfg.shape is not None:
        out["shape"] = _shape_to_gym_dict(cfg.shape)
    return out


_SUPPORTED_GYM_RIGID_OVERRIDES = frozenset(
    {
        "init_pos",
        "init_rot",
        "init_local_pose",
        "body_type",
        "body_scale",
        "render_enabled",
        "attrs",
        "shape",
        "visuals",
        "asset_physics_mode",
        "source_pose_mode",
    }
)
_SUPPORTED_GYM_ARTICULATION_OVERRIDES = frozenset(
    {
        "init_pos",
        "init_rot",
        "init_local_pose",
        "body_scale",
        "init_qpos",
        "init_qpos_joint_names",
        "qpos_limits",
        "root_props",
        "joint_drive_props",
        "attrs",
        "link_attrs",
        "asset_physics_mode",
        "source_pose_mode",
        "urdf_read_inertia",
        "build_pk_chain",
        "compute_uv",
    }
)
_SUPPORTED_GYM_VISUAL_OVERRIDES = frozenset(
    {
        "init_pos",
        "init_rot",
        "init_local_pose",
        "source_pose_mode",
        "shape",
    }
)


def _validate_gym_entity_overrides(
    fragment: Any,
    entity_overrides: Mapping[str, Mapping[str, Any]],
) -> None:
    """Reject entity_overrides fields that the Gym adapter cannot preserve."""
    from embodichain.lab.sim.cfg import ArticulationCfg, RigidObjectCfg, VisualObjectCfg

    by_uid = {str(cfg.uid): cfg for cfg in fragment.entities}
    for uid, patch in entity_overrides.items():
        cfg = by_uid.get(str(uid))
        if cfg is None:
            continue
        if isinstance(cfg, ArticulationCfg):
            allowed = _SUPPORTED_GYM_ARTICULATION_OVERRIDES
        elif isinstance(cfg, VisualObjectCfg):
            allowed = _SUPPORTED_GYM_VISUAL_OVERRIDES
        elif isinstance(cfg, RigidObjectCfg):
            allowed = _SUPPORTED_GYM_RIGID_OVERRIDES
        else:
            continue
        unsupported = sorted(set(patch) - allowed)
        if unsupported:
            raise ValueError(
                f"Gym scene adapter cannot preserve entity_overrides fields "
                f"{unsupported} for entity {uid!r} ({type(cfg).__name__})."
            )


def _light_to_gym_dict(cfg: Any) -> dict[str, Any]:
    if hasattr(cfg, "to_dict"):
        return dict(cfg.to_dict())
    return {
        "uid": str(cfg.uid),
        "light_type": str(cfg.light_type),
        "color": [float(v) for v in cfg.color],
        "intensity": float(cfg.intensity),
    }


def resolve_scene_for_gym(
    scene: str | SceneSpec,
    *,
    physics_backend: str,
    seed: int | None = None,
    params: Mapping[str, Any] | None = None,
    include_presentation: bool = False,
    presentation_pack: str | None = None,
    exclude_uids: Sequence[str] = (),
    entity_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    data_root: Path | None = None,
    offline: bool = False,
    num_envs: int = 1,
) -> ResolvedGymScene:
    """Expand a registered scene into Gym ``simulation`` dictionaries.

    Respects the file-owned Gym physics contract: ``physics_backend`` is
    validated against ``spec.runtime.physics_backends`` and never overwritten.
    """
    from embodichain.lab.sim.cfg import ArticulationCfg, RigidObjectCfg, VisualObjectCfg

    spec = scene if isinstance(scene, SceneSpec) else get_scene_spec(scene)
    resolved_params = spec.resolve_params(params) if spec.params else dict(params or {})
    compat = check_scene_compatibility(
        spec,
        physics_backend=physics_backend,
        require_physical=True,
        require_multi_env=num_envs > 1,
        presentation_pack=presentation_pack,
        params=resolved_params if spec.params else None,
    )
    if not compat.compatible:
        raise ValueError(
            f"Scene {spec.scene_id!r} cannot be used for Gym deployment: "
            + "; ".join(compat.reasons)
        )

    provider = resolve_scene_provider(spec)
    try:
        artifacts = provider.prepare(
            spec,
            data_root=data_root,
            offline=offline,
            include_presentation=include_presentation,
            presentation_pack=presentation_pack,
            params=resolved_params,
        )  # type: ignore[call-arg]
    except TypeError:
        artifacts = provider.prepare(spec, data_root=data_root, offline=offline)

    build_opts = SceneBuildOptions(
        physics_backend=physics_backend,
        seed=seed,
        params=resolved_params,
        include_presentation=include_presentation,
        presentation_pack=presentation_pack,
        needs_rendering=include_presentation,
        exclude_uids=tuple(exclude_uids),
        entity_overrides=dict(entity_overrides or {}),
        num_envs=num_envs,
    )
    build = provider.build_scene(spec, artifacts=artifacts, options=build_opts)

    simulation: dict[str, Any] = {}
    if build.usd_cfg is not None:
        if exclude_uids or entity_overrides:
            raise ValueError(
                f"Scene {spec.scene_id!r} uses whole-scene USD import and does not "
                "support fragment-level exclude_uids or entity_overrides."
            )
        simulation["usd_scene"] = (
            build.usd_cfg.to_dict()
            if hasattr(build.usd_cfg, "to_dict")
            else {
                "name": build.usd_cfg.name,
                "source": {"file_path": str(build.usd_cfg.source.file_path)},
            }
        )

    background: list[dict[str, Any]] = []
    rigid_object: list[dict[str, Any]] = []
    articulation: list[dict[str, Any]] = []
    visual_object: list[dict[str, Any]] = []

    fragment = build.fragment
    if fragment is not None and entity_overrides:
        _validate_gym_entity_overrides(fragment, entity_overrides)
    if fragment is not None and (exclude_uids or entity_overrides):
        # Providers that already filtered entities will not contain excluded UIDs.
        present = {cfg.uid for cfg in fragment.entities}
        pending_exclude = [u for u in exclude_uids if u in present]
        if pending_exclude or entity_overrides:
            fragment = apply_scene_entity_filters(
                fragment,
                exclude_uids=pending_exclude,
                entity_overrides=entity_overrides,
            )

    if fragment is not None:
        for cfg in fragment.entities:
            if isinstance(cfg, ArticulationCfg):
                articulation.append(_articulation_to_gym_dict(cfg))
            elif isinstance(cfg, VisualObjectCfg):
                visual_object.append(_visual_to_gym_dict(cfg))
            elif isinstance(cfg, RigidObjectCfg):
                entry = _rigid_to_gym_dict(cfg)
                if cfg.body_type == "static":
                    background.append(entry)
                else:
                    rigid_object.append(entry)

    if include_presentation and build.presentation_fragment is not None:
        for cfg in build.presentation_fragment.entities:
            if isinstance(cfg, VisualObjectCfg):
                visual_object.append(_visual_to_gym_dict(cfg))
            elif isinstance(cfg, RigidObjectCfg):
                background.append(_rigid_to_gym_dict(cfg))

    if background:
        simulation["background"] = background
    if rigid_object:
        simulation["rigid_object"] = rigid_object
    if articulation:
        simulation["articulation"] = articulation
    if visual_object:
        simulation["visual_object"] = visual_object
    if include_presentation and build.lights:
        simulation["light"] = {
            "direct": [_light_to_gym_dict(light) for light in build.lights]
        }

    resolved_anchors = dict(spec.anchor_map())
    if build.anchors:
        resolved_anchors.update(build.anchors)

    return ResolvedGymScene(
        scene_id=spec.scene_id,
        simulation=simulation,
        anchors=resolved_anchors,
        regions=dict(build.regions) if build.regions else spec.region_map(),
        terrain_data=build.terrain_data,
        recipe=build.recipe,
        enable_ground_plane=spec.runtime.enable_ground_plane,
        fingerprint=build.fingerprint
        or spec.fingerprint(
            params=resolved_params,
            seed=(
                build_opts.seed
                if build_opts.seed is not None
                else spec.runtime.default_seed
            ),
            presentation_pack=presentation_pack,
            physics_backend=physics_backend,
        ),
        metadata=deepcopy(dict(build.metadata)),
    )
