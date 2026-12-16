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
"""Comparison membership and shared direct-lighting inputs, without render imports."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "SPLATTING_ENGINES",
    "RELIGHTING_ENGINES",
    "canonical_engine",
    "canonical_approach",
    "case_approach",
    "case_indirect",
    "relighting_case_profile",
    "relighting_profile_matches",
    "load_relighting_rig",
    "relighting_lights",
    "relighting_gaussian_pose",
    "mesh_proxy_companion",
    "report_payload",
    "public_result",
    "public_payload",
]

SPLATTING_ENGINES = (
    "dexsim-splatting",
    "dexsim-hlod",
    "dexsim-bit-compressed",
    "genesis-nyx",
)
RELIGHTING_ENGINES = (
    "dexsim-hybrid-raytracing",
    "dexsim-hybrid-raytracing-indirect",
    "dexsim-raytrace",
    "dexsim-raytrace-quality",
    "isaacsim",
)


def case_indirect(engine: str) -> bool:
    """Whether a measured case enables Gaussian indirect lighting."""
    return engine in ("isaacsim", "dexsim-raytrace-quality") or engine.endswith(
        "-indirect"
    )


def case_approach(engine: str) -> str:
    """Map a case identity to the underlying Gaussian pipeline."""
    if engine.startswith("dexsim-hybrid-raytracing"):
        return "hybrid-raytracing"
    if engine.startswith("dexsim-raytrace"):
        return "raytrace"
    return "splatting"


def canonical_engine(value: str) -> str:
    """Normalize public pipeline spellings used by comparison callers."""

    return {
        "dexsim-hybrid-raytrace": "dexsim-hybrid-raytracing",
        "raytrace-quality": "dexsim-raytrace-quality",
    }.get(value, value)


def relighting_case_profile(engine: str, max_bounces: int = 8) -> dict[str, Any]:
    """Return the declared per-case render contract, independent of render imports."""
    if engine not in RELIGHTING_ENGINES:
        raise ValueError(f"unknown relighting case: {engine}")
    quality = engine == "dexsim-raytrace-quality"
    dexsim = engine.startswith("dexsim-")
    bounces = 16 if quality else max_bounces
    profile: dict[str, Any] = {
        "render_preset": "raytrace-quality" if quality else "default",
        "max_bounces": bounces,
        "samples_per_pixel": 1,
        "indirect_lighting_enabled": case_indirect(engine),
        "tone_mapping": {
            "enabled": True,
            "operator": "aces" if dexsim else "modified-reinhard",
            "exposure": 1.0,
        },
    }
    if dexsim:
        profile["min_bounces"] = 8 if quality else 4
        profile["jitter_primary_rays"] = quality
        profile["gaussian_settings"] = {
            "split_glass_paths": True,
            "use_trace_threshold": not quality,
            "num_primary_bounce": 0,
            "num_secondary_bounce": (
                0 if quality else bounces if case_approach(engine) == "raytrace" else 1
            ),
            "use_shadow_threshold": False,
            "num_shadow_bounce": 0,
            "use_first_splat_ray_origin": False,
            "use_normal_confidence": False,
            "proxy_min_opacity": 0.0 if quality else 0.05,
        }
    return profile


def relighting_profile_matches(
    row: Mapping[str, Any], profile: Mapping[str, Any]
) -> bool:
    """Check saved settings before reusing a cell under a declared case profile."""
    budget = row.get("path_budgets") or {}
    if (
        budget.get("max_bounces") != profile["max_bounces"]
        or budget.get("samples_per_pixel") != profile["samples_per_pixel"]
        or row.get("indirect_lighting_enabled")
        is not profile["indirect_lighting_enabled"]
        or row.get("render_preset", "default") != profile["render_preset"]
        or row.get("tone_mapping") != profile["tone_mapping"]
        or (
            "jitter_primary_rays" in profile
            and row.get("jitter_primary_rays") is not profile["jitter_primary_rays"]
        )
        or (
            "min_bounces" in profile
            and budget.get("min_bounces") != profile["min_bounces"]
        )
    ):
        return False
    actual = row.get("gaussian_quality_settings") or {}
    for field, expected in profile.get("gaussian_settings", {}).items():
        value = actual.get(field)
        if isinstance(expected, float):
            if not isinstance(value, (int, float)) or not math.isclose(
                value, expected, abs_tol=1e-7
            ):
                return False
        elif value != expected:
            return False
    return True


def canonical_approach(value: str) -> str:
    """Normalize public CLI pipeline spellings."""
    return {
        "hybrid-raytrace": "hybrid-raytracing",
        "hybrid-ray-tracing": "hybrid-raytracing",
        "raytracing": "raytrace",
        "ray-tracing": "raytrace",
    }.get(value, value)


def load_relighting_rig(path: Path) -> dict[str, Any]:
    """Read shared scene inputs; each measured case owns its indirect mode."""
    rig = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(rig, dict)
        or not isinstance(rig.get("lights"), list)
        or not rig["lights"]
    ):
        raise ValueError("relighting rig requires a nonempty lights list")
    if rig.get("camera_coordinate_frame", "world") != "world":
        raise ValueError("relighting cameras must be authored in world space")
    if rig.get("point_light_policy") == "two-bush-lights-only":
        placement = rig.get("light_placement") or {}
        if (
            len(rig["lights"]) != 2
            or rig.get("light_coordinate_frame", "world") != "world"
            or placement.get("state") != "blender-bush"
            or "camera_offsets_m" in placement
            or "distance_from_camera_m" in placement
        ):
            raise ValueError(
                "bush-only lighting requires exactly two fixed world-space bush points"
            )
    if rig.get("light_coordinate_frame", "world") not in ("world", "garden-reference"):
        raise ValueError("light_coordinate_frame must be world or garden-reference")
    ambient = rig.get("gaussian_ambient", 0.0)
    if (
        not isinstance(ambient, (int, float))
        or not math.isfinite(ambient)
        or ambient < 0
    ):
        raise ValueError("gaussian_ambient must be finite and nonnegative")
    point_intensity = rig.get("dexsim_point_light_intensity", 25.0)
    if (
        not isinstance(point_intensity, (int, float))
        or not math.isfinite(point_intensity)
        or point_intensity < 0
    ):
        raise ValueError("dexsim_point_light_intensity must be finite and nonnegative")
    for light in rig["lights"]:
        if not isinstance(light, dict):
            raise ValueError("each point light must be a JSON object")
        for field in ("position", "color"):
            vector = light.get(field)
            if (
                not isinstance(vector, list)
                or len(vector) != 3
                or not all(
                    isinstance(value, (int, float)) and math.isfinite(value)
                    for value in vector
                )
            ):
                raise ValueError(
                    f"each point light needs a finite {field} RGB/XYZ triple"
                )
        intensity = light.get("intensity")
        if (
            not isinstance(intensity, (int, float))
            or not math.isfinite(intensity)
            or intensity < 0
        ):
            raise ValueError("each point light needs a finite nonnegative intensity")
    for field in ("gaussian_rotation_deg", "gaussian_location"):
        vector = rig.get(field, [0.0, 0.0, 0.0])
        if (
            not isinstance(vector, list)
            or len(vector) != 3
            or not all(
                isinstance(value, (int, float)) and math.isfinite(value)
                for value in vector
            )
        ):
            raise ValueError(f"{field} must be a finite XYZ triple")
    animation = rig.get("mesh_animation") or {}
    if animation.get("enabled", False):
        required = (
            "fps",
            "start_seconds",
            "orbit_speed",
            "yaw_speed",
            "yaw_phase_scale",
            "x_amplitude",
            "y_amplitude",
            "z_amplitude",
            "z_orbit_scale",
            "lawn_slope",
        )
        if (
            any(
                not isinstance(animation.get(field), (int, float))
                or not math.isfinite(animation[field])
                for field in required
            )
            or animation["fps"] <= 0
        ):
            raise ValueError(
                "mesh animation requires finite parameters and positive fps"
            )
        props = rig.get("mesh_props")
        if not isinstance(props, list) or not props:
            raise ValueError("enabled mesh animation requires mesh_props")
        names = set()
        for prop in props:
            if (
                prop.get("name") in names
                or prop.get("shape") not in ("sphere", "cube")
                or not isinstance(prop.get("size"), (int, float))
                or prop["size"] <= 0
            ):
                raise ValueError(
                    "mesh props need unique names, supported shapes and positive sizes"
                )
            names.add(prop["name"])
            if len(prop.get("center", [])) != 3 or not all(
                math.isfinite(float(value)) for value in prop["center"]
            ):
                raise ValueError("mesh prop centers must be finite XYZ triples")
            if len((prop.get("material") or {}).get("base_color", [])) != 3:
                raise ValueError("mesh props require RGB material colors")
    return rig


def relighting_lights(
    rig: Mapping[str, Any], *, engine: str | None = None
) -> list[dict[str, Any]]:
    """Resolve shared positions and engine-specific scene-intensity inputs."""
    lights = copy.deepcopy(rig["lights"])
    if engine == "dexsim":
        for light in lights:
            light["intensity"] = float(rig.get("dexsim_point_light_intensity", 25.0))
    if rig.get("light_coordinate_frame", "world") == "world":
        return lights
    import numpy as np

    reference = relighting_gaussian_pose(
        {
            "gaussian_rotation_deg": (rig.get("light_placement") or {}).get(
                "reference_rotation_deg", [-90.0, 0.0, 0.0]
            )
        }
    )
    reference_to_world = np.asarray(relighting_gaussian_pose(rig)) @ np.linalg.inv(
        np.asarray(reference)
    )
    for light in lights:
        light["reference_position"] = light["position"][:]
        light["position"] = (
            reference_to_world @ np.asarray([*light["position"], 1.0])
        )[:3].tolist()
    return lights


def relighting_gaussian_pose(rig: Mapping[str, Any]) -> list[list[float]]:
    """Return the shared asset-to-world transform using Euler XYZ degrees."""
    x, y, z = (
        math.radians(value) for value in rig.get("gaussian_rotation_deg", [0, 0, 0])
    )
    cx, cy, cz, sx, sy, sz = (
        math.cos(x),
        math.cos(y),
        math.cos(z),
        math.sin(x),
        math.sin(y),
        math.sin(z),
    )
    rotation = [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
    location = rig.get("gaussian_location", [0, 0, 0])
    return [rotation[index] + [float(location[index])] for index in range(3)] + [
        [0.0, 0.0, 0.0, 1.0]
    ]


def mesh_proxy_companion(ply: Path) -> Path:
    """Require the packaged relighting companion before starting a renderer."""
    path = Path(str(ply) + ".gsmesh")
    if not path.is_file():
        raise ValueError(
            f"mesh-proxy relighting requires the existing companion: {path}"
        )
    return path


def _strip_result_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    engine = str(result.get("case_engine") or result.get("engine") or "").lower()
    if engine != "dexsim" and not engine.startswith("dexsim-"):
        return result
    for field in (
        "gaussian_profile",
        "lod_trace",
        "raster_module",
        "shared_resource_id",
        "resident_count",
        "resident_attribute_bytes",
        "host_node_count",
        "error_log_tail",
        "log_path",
    ):
        result.pop(field, None)
    if result.get("status") != "ok":
        result.pop("reason", None)
    if isinstance(result.get("compression"), dict):
        result["compression"] = {
            field: result["compression"][field]
            for field in (
                "tier",
                "source_sha256",
                "gaussian_count",
                "sh_degree",
                "source_asset",
                "asset_fingerprint",
                "source_fingerprint",
                "lineage_verified",
            )
            if field in result["compression"]
        }
    if isinstance(result.get("metrics"), dict):
        for field in (
            "projected_fraction",
            "intersections_per_projected_splat",
            "projected_splats_per_second",
            "tile_intersections_per_second",
        ):
            result["metrics"].pop(field, None)
    return result


def public_result(row: Mapping[str, Any]) -> dict[str, Any]:
    """Copy one result without native diagnostics; do not reinterpret its status.

    Frame times, external performance/memory/quality metrics and render/input
    contracts are preserved. Failure details belong to local diagnostics.
    """
    return _strip_result_diagnostics(copy.deepcopy(dict(row)))


def public_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a persisted payload, stripping native diagnostics from nested rows.

    Unlike :func:`report_payload`, this does not select cases, normalize names,
    validate a contract or replace a measurement status.
    """
    result = copy.deepcopy(dict(payload))

    def clean(value: Any) -> None:
        if isinstance(value, dict):
            _strip_result_diagnostics(value)
            for child in value.values():
                clean(child)
        elif isinstance(value, list):
            for child in value:
                clean(child)

    clean(result)
    return result


def report_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize old IDs and exclude incompatible historical rows from the HTML."""
    result = copy.deepcopy(dict(payload))
    config = result.setdefault("configuration", {})
    mode = config.get("comparison", "splatting")
    if mode not in ("splatting", "relighting"):
        raise ValueError(f"unknown comparison mode: {mode}")
    allowed = set(RELIGHTING_ENGINES if mode == "relighting" else SPLATTING_ENGINES)
    if mode == "splatting":
        allowed.update(("gsplat", "ovrtx"))
    omitted = {
        engine
        for engine in result.get("excluded_comparison_engines", [])
        if not str(engine).startswith("dexsim-raytrace-indirect")
    }
    quality_config = (result.get("provenance") or {}).get("quality_configuration")
    for key in ("results", "summary", "image_results", "reference_results"):
        if key not in result:
            continue
        # A separately captured visual phase owns its own recorded inputs.
        # Historical efficiency rows always retain the batch contract.
        row_config = config
        if (
            key == "image_results"
            and mode == "relighting"
            and isinstance(quality_config, Mapping)
            and quality_config.get("comparison") == "relighting"
            and quality_config.get("capture_only") is True
        ):
            row_config = quality_config
        rows = []
        for row in result[key]:
            engine = canonical_engine(
                str(row.get("case_engine") or row.get("engine", ""))
            )
            row["case_engine"] = engine
            if engine not in allowed:
                if engine == "dexsim-raytrace-indirect":
                    continue
                omitted.add(engine)
                continue
            if mode == "relighting":
                # Saved direct-only IsaacSim reports retain their declared
                # profile; new runs use full native indirect/mesh lighting.
                expected_indirect = (row_config.get("indirect_modes") or {}).get(
                    engine,
                    engine == "dexsim-raytrace-quality"
                    or engine.endswith("-indirect")
                    or (
                        engine == "isaacsim"
                        and row_config.get("isaac_lighting_profile") == "full-effects"
                    ),
                )
                row["quality"] = {
                    "status": "not_applicable",
                    "reason": "visual relighting comparison",
                }
                row.pop("sample_validation", None)
                for metric in ("psnr_db", "ssim", "worst_camera_psnr_db"):
                    row.get("metrics", {}).pop(metric, None)
                # Successful historical/emissive captures must never become relighting evidence.
                if row.get("status") == "ok" and (
                    row.get("comparison") != "relighting"
                    or row.get("indirect_lighting_enabled") is not expected_indirect
                    or row.get("output_srgb")
                    is not row_config.get("output_srgb", False)
                    or (
                        (row_config.get("tone_mapping") or {}).get("enabled")
                        and (row.get("tone_mapping") or {}).get("enabled") is not True
                    )
                    or (
                        engine == "isaacsim"
                        and row_config.get("isaac_lighting_profile") == "full-effects"
                        and (
                            row.get("isaac_lighting_profile") != "full-effects"
                            or row.get("mesh_light_sampling_enabled") is not True
                        )
                    )
                    or not (row.get("relighting_rig") or {}).get("sha256")
                    or (row.get("relighting_rig") or {}).get("sha256")
                    != (row_config.get("relighting_rig") or {}).get("sha256")
                    or (
                        row_config.get("dexsim_rt_mode") == "dlss-rr"
                        and row.get("reconstruction_mode") != "DLSS_RR"
                    )
                    or (
                        (row_config.get("mesh_animation") or {}).get("enabled", False)
                        and not (row.get("mesh_animation") or {}).get(
                            "motion_verified", False
                        )
                    )
                    or (
                        engine in (row_config.get("case_profiles") or {})
                        and not relighting_profile_matches(
                            row, row_config["case_profiles"][engine]
                        )
                    )
                ):
                    omitted.add(
                        engine + " (unverified lighting/reconstruction contract)"
                    )
                    continue
            row = public_result(row)
            if engine.startswith("dexsim-") and row.get("status") != "ok":
                row["reason"] = (
                    "No completed measurement is available; inspect local diagnostics."
                )
            rows.append(row)
        result[key] = rows
    config["engines"] = [
        canonical_engine(e)
        for e in config.get("engines", [])
        if canonical_engine(e) in allowed
    ]
    config["skipped_cells"] = [
        canonical_engine(str(cell).partition(":")[0])
        + ":"
        + str(cell).partition(":")[2]
        for cell in config.get("skipped_cells", [])
        if canonical_engine(str(cell).partition(":")[0]) in allowed
    ]
    for field in ("case_profiles", "indirect_modes", "case_lighting"):
        if isinstance(config.get(field), dict):
            config[field] = {
                engine: value
                for engine, value in config[field].items()
                if canonical_engine(engine) in allowed
            }
    config["reference_engine"] = (
        canonical_engine(config.get("reference_engine") or "gsplat")
        if mode == "splatting"
        else "none"
    )
    result["excluded_comparison_engines"] = sorted(omitted)
    return result
