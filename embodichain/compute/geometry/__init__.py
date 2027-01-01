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

"""Lazy numerical geometry kernels; private Warp consumers remain independent."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "aabb_overlap_depth",
    "aabb_separation",
    "aabb_containment_violation",
    "group_height_offset",
    "transform_aabbs",
    "triangle_geometry",
    "nearest_half_turn_pose",
    "rotate_rigid_grasp",
    "transform_vertex_bounds",
    "aabb_sphere_cover",
    "convex_projection_distance_to_origin",
    "axis_contact_pose",
    "signed_distance_to_polygon",
    "CURRICULUM_TERRAIN_SEQUENCE",
    "GeneratedTerrain",
    "VALID_TERRAIN_TYPES",
    "generate_curriculum_terrain",
    "generate_terrain_tile_heightfield",
    "sample_heightfield_elevation",
    "triangulate_heightfield",
]

_EXPORT_MODULES = {
    "aabb_overlap_depth": "aabb",
    "aabb_separation": "aabb",
    "aabb_containment_violation": "aabb",
    "group_height_offset": "aabb",
    "transform_aabbs": "transforms",
    "triangle_geometry": "mesh",
    "nearest_half_turn_pose": "rigid",
    "rotate_rigid_grasp": "rigid",
    "transform_vertex_bounds": "mesh_bounds",
    "aabb_sphere_cover": "mesh_bounds",
    "convex_projection_distance_to_origin": "convex_projection",
    "axis_contact_pose": "rigid",
    "signed_distance_to_polygon": "polygon",
    "CURRICULUM_TERRAIN_SEQUENCE": "terrain",
    "GeneratedTerrain": "terrain",
    "VALID_TERRAIN_TYPES": "terrain",
    "generate_curriculum_terrain": "terrain",
    "generate_terrain_tile_heightfield": "terrain",
    "sample_heightfield_elevation": "terrain",
    "triangulate_heightfield": "terrain",
}


def __getattr__(name: str) -> Any:
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value
