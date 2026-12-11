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

"""Shared Preview V4 scene and validation for the two R-04 engines."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from scripts.benchmark.tech_reports.assets.rendering.r04_assets import sha256_file

__all__ = [
    "ARENA_SPACING_M",
    "BODY_POSITION_M",
    "PHYSICS_DT_S",
    "RENDER_DT_S",
    "VIEW_SEED",
    "Workload",
    "capture_metrics",
    "comparison_views",
    "load_workload",
    "pose_matrices",
    "rotation_error",
    "save_json",
]

ARENA_SPACING_M = 6.0
BODY_POSITION_M = (0.38, 0.16, 0.125)
PHYSICS_DT_S = 1 / 240
RENDER_DT_S = 1 / 30
VIEW_SEED = 20261014
_MATERIALS = {
    "polished_metal": {
        "material_type": "BRDF_GGX_SMITH",
        "base_color": (0.83, 0.6, 0.2, 1),
        "metallic": 1.0,
        "roughness": 0.035,
    },
    "rough_metal": {
        "material_type": "BRDF_GGX_SMITH",
        "base_color": (0.6, 0.65, 0.7, 1),
        "metallic": 1.0,
        "roughness": 0.4,
    },
    "glass": {
        "material_type": "BSDF_SPECULAR",
        "base_color": (0.98, 1, 1, 1),
        "transmission": 1.0,
        "ior": 1.5,
        "thin_walled": True,
    },
    "rough_glass": {
        "material_type": "BSDF_GGX_SMITH",
        "base_color": (0.9, 0.98, 1, 1),
        "transmission": 1.0,
        "ior": 1.45,
        "roughness": 0.18,
        "thin_walled": True,
    },
}


class Workload(NamedTuple):
    """Resolved scene, geometry and ordered views shared by both engines."""

    asset_dir: Path
    objects: list[dict[str, Any]]
    camera_model: dict[str, float]
    lighting: dict[str, Any]
    views: list[dict[str, Any]]
    identity: dict[str, Any]


def comparison_views(count: int) -> list[dict[str, Any]]:
    """Reproduce the source views and repeat the frozen 1024-view sequence."""
    rng = random.Random(VIEW_SEED)
    views = []
    for _ in range(min(count, 1024)):
        azimuth = math.radians(rng.uniform(0.0, 360.0))
        elevation = math.radians(rng.uniform(25.0, 60.0))
        views.append(
            {
                "name": "external_front",
                "eye": [
                    2.4 * math.cos(elevation) * math.cos(azimuth),
                    2.4 * math.cos(elevation) * math.sin(azimuth),
                    0.22 + 2.4 * math.sin(elevation),
                ],
                "target": [0.0, 0.0, 0.22],
                "up": [0.0, 0.0, 1.0],
            }
        )
    return [views[index % 1024] for index in range(count)]


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def load_workload(
    asset_root: Path, arenas: int, scene_profile: str, asset_files: list[dict]
) -> Workload:
    """Resolve geometry and confirm the worker sees the verified input bytes."""
    expected = {
        record["path"].split("franka_workstation/", 1)[1]: record["sha256"]
        for record in asset_files
    }
    asset_dir = asset_root / "franka_workstation"
    for name, digest in expected.items():
        if sha256_file(asset_dir / name) != digest:
            raise ValueError(f"R-04 input changed after preparation: {name}")
    scene = json.loads((asset_dir / "scene.json").read_text(encoding="utf-8"))
    objects = list(scene["objects"])
    names = {obj["uid"] for obj in objects}
    meshes = {
        obj["geometry"]["path"] for obj in objects if obj["geometry"]["kind"] == "mesh"
    }
    if (
        len(objects) != 35
        or len(names) != 35
        or "blue_block" not in names
        or meshes != expected.keys() - {"scene.json"}
    ):
        raise ValueError("Unexpected Preview V4 objects or mesh references")

    # The source comparison palette has four spheres, with no material overrides.
    if scene_profile == "enriched":
        for index, (name, material) in enumerate(_MATERIALS.items()):
            pose = np.eye(4)
            pose[:3, 3] = [(index - 2.5) * 0.18, -0.46, 0.055]
            objects.append(
                {
                    "uid": f"material_{name}",
                    "geometry": {"kind": "sphere", "radius": 0.055},
                    "world_from_object": pose.tolist(),
                    "material": {
                        "base_color_linear": material["base_color"][:3],
                        "roughness": material.get("roughness", 0.0),
                        "metallic": material.get("metallic", 0.0),
                        "transmission": material.get("transmission", 0.0),
                        "ior": material.get("ior", 1.5),
                    },
                    "dexsim_material": material,
                }
            )
    views = comparison_views(arenas)
    return Workload(
        asset_dir,
        objects,
        scene["camera_model"],
        scene["lighting"],
        views,
        {
            "asset_closure_sha256": _digest(expected),
            "view_sha256": _digest(views),
            "workload_sha256": _digest(objects),
            "objects_per_arena": len(objects),
            "robot_meshes_per_arena": len(meshes),
        },
    )


def rotation_error(poses: np.ndarray, initial: np.ndarray, angle: float) -> dict:
    """Check all XYZW rigid body poses against the known free Z rotation."""
    if poses.shape != initial.shape or not np.isfinite(poses).all():
        raise ValueError("Invalid GPU physics poses")
    quat = poses[:, :4].astype(np.float64)
    norms = np.linalg.norm(quat, axis=1)
    if np.any(norms == 0):
        raise ValueError("Zero GPU physics quaternion")
    quat /= norms[:, None]
    target = np.array([0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)])
    error = 2 * np.arccos(np.clip(np.abs(quat @ target), 0, 1))
    drift = np.linalg.norm(poses[:, 4:] - initial[:, 4:], axis=1)
    result = {
        "max_rotation_error_rad": float(error.max()),
        "max_position_drift_m": float(drift.max()),
    }
    if (
        result["max_rotation_error_rad"] >= 0.001
        or result["max_position_drift_m"] >= 0.003
    ):
        raise ValueError(f"GPU physics fixture diverged: {result}")
    return result


def capture_metrics(rgb: np.ndarray, depth: np.ndarray, arenas: int, size: int) -> dict:
    """Reject invalid RGBD and camera rows, including the final arena."""
    if (
        rgb.shape != (arenas, size, size, 3)
        or rgb.dtype != np.uint8
        or depth.shape != (arenas, size, size)
        or not np.issubdtype(depth.dtype, np.floating)
    ):
        raise ValueError(f"Invalid RGBD shapes or dtypes: {rgb.shape}, {depth.shape}")
    # Bound the floating-point validation scratch to a single camera.
    spread = [float(image.std(axis=(0, 1)).mean()) for image in rgb]
    coverage = [
        float((np.isfinite(view) & (view > 0) & (view < 8)).mean()) for view in depth
    ]
    if min(spread) <= 1 or min(coverage) <= 0.05:
        raise ValueError("Blank or missing Preview V4 camera output")
    return {
        "rgb_std_min": min(spread),
        "valid_depth_fraction_min": min(coverage),
        "valid_depth_fraction_mean": sum(coverage) / arenas,
    }


def pose_matrices(positions: np.ndarray, quaternions: np.ndarray) -> np.ndarray:
    """Convert public XYZW camera orientations to OpenGL camera-to-Arena matrices."""
    q = np.array(quaternions, dtype=float)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    output = np.tile(np.eye(4), (len(q), 1, 1))
    output[:, :3, 3] = positions
    output[:, :3, :3] = np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=1,
    ).reshape(-1, 3, 3)
    return output


def save_json(path: Path, value: object) -> None:
    """Write strict JSON atomically for readers of in-progress evidence."""
    pending = path.with_suffix(".pending")
    pending.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pending.replace(path)
