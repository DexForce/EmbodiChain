# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Extension wrapper binding core ``compute.geometry.terrain`` to scene persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from embodichain.compute.geometry.terrain import (
    CURRICULUM_TERRAIN_SEQUENCE,
    GeneratedTerrain,
    VALID_TERRAIN_TYPES,
    generate_curriculum_terrain as generate_locomotion_terrain,
    sample_heightfield_elevation,
)

__all__ = [
    "CURRICULUM_TERRAIN_SEQUENCE",
    "GeneratedTerrain",
    "VALID_TERRAIN_TYPES",
    "generate_locomotion_terrain",
    "sample_heightfield_elevation",
    "save_terrain_bundle",
]


def save_terrain_bundle(terrain: GeneratedTerrain, output_dir: Path) -> Path:
    """Persist ``terrain.npz`` and ``terrain.json`` for locomotion RL tasks."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "terrain.npz",
        vertices=terrain.vertices,
        triangles=terrain.triangles,
        origins=terrain.origins,
        heightfield=terrain.heightfield,
    )
    meta = {
        "schema": "embodichain.locomotion-terrain/v1",
        "terrain_types": list(terrain.terrain_types),
        "tile_size_m": terrain.tile_size_m,
        "horizontal_scale": terrain.horizontal_scale,
        "grid_shape": [int(terrain.origins.shape[0]), int(terrain.origins.shape[1])],
        "bounds_min": list(terrain.bounds_min),
        "bounds_max": list(terrain.bounds_max),
    }
    (out / "terrain.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return out
