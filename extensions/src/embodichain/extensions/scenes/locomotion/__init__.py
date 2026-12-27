# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Locomotion terrain course scene providers and procedural terrain generators."""

from __future__ import annotations

from ._terrain_gen import (
    CURRICULUM_TERRAIN_SEQUENCE,
    VALID_TERRAIN_TYPES,
    GeneratedTerrain,
    generate_locomotion_terrain,
    save_terrain_bundle,
)
from .terrain_course import LocomotionTerrainCourseSceneProvider

__all__ = [
    "CURRICULUM_TERRAIN_SEQUENCE",
    "GeneratedTerrain",
    "LocomotionTerrainCourseSceneProvider",
    "VALID_TERRAIN_TYPES",
    "generate_locomotion_terrain",
    "save_terrain_bundle",
]
