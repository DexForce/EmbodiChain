# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Pure-NumPy deterministic Z-up procedural locomotion terrain generator."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

__all__ = [
    "CURRICULUM_TERRAIN_SEQUENCE",
    "GeneratedTerrain",
    "VALID_TERRAIN_TYPES",
    "generate_locomotion_terrain",
    "save_terrain_bundle",
]

VALID_TERRAIN_TYPES: tuple[str, ...] = (
    "flat",
    "slope",
    "stairs_up",
    "stairs_down",
    "stepping_stones",
    "narrow_bridge",
    "rough_heightfield",
    "curriculum_grid",
)

CURRICULUM_TERRAIN_SEQUENCE: tuple[str, ...] = (
    "slope",
    "stairs_up",
    "stepping_stones",
    "rough_heightfield",
    "narrow_bridge",
    "stairs_down",
)


@dataclass(frozen=True)
class GeneratedTerrain:
    """Explicit Z-up terrain mesh and curriculum grid origins."""

    vertices: np.ndarray
    triangles: np.ndarray
    origins: np.ndarray
    heightfield: np.ndarray
    terrain_types: tuple[str, ...]
    tile_size_m: float
    horizontal_scale: float
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


def _tile_heightfield(
    terrain_type: str,
    *,
    nx: int,
    ny: int,
    tile_size_m: float,
    difficulty: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Generate one ``(nx, ny)`` height tile and its center spawn-pad elevation."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    xs = np.linspace(-tile_size_m * 0.5, tile_size_m * 0.5, nx, dtype=np.float64)
    ys = np.linspace(-tile_size_m * 0.5, tile_size_m * 0.5, ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    rr = np.hypot(xx, yy)
    pad_radius = min(1.0, tile_size_m * 0.18)

    if terrain_type == "flat":
        h = np.zeros((nx, ny), dtype=np.float64)
        return h, 0.0

    if terrain_type == "slope":
        # Pyramid / ramp centered on flat spawn pad, max grade ~0.22 at d=1.
        slope_tan = 0.05 + 0.18 * d
        dist_from_pad = np.maximum(0.0, np.maximum(np.abs(xx), np.abs(yy)) - pad_radius)
        peak_h = slope_tan * (tile_size_m * 0.45 - pad_radius)
        h = np.clip(peak_h - slope_tan * dist_from_pad, 0.0, peak_h)
        # Keep center pad at plateau elevation for smooth descent/ascent.
        return h, float(peak_h)

    if terrain_type in {"stairs_up", "stairs_down"}:
        step_height = 0.04 + 0.12 * d
        step_width = 0.36
        ring_dist = np.maximum(0.0, np.maximum(np.abs(xx), np.abs(yy)) - pad_radius)
        steps = np.floor(ring_dist / step_width)
        max_steps = max(1.0, float(np.max(steps)))
        if terrain_type == "stairs_up":
            h = np.minimum(steps, min(max_steps, 5.0)) * step_height
            return h, 0.0
        # stairs_down: center platform elevated, steps descend outward.
        plateau = min(max_steps, 5.0) * step_height
        h = np.maximum(0.0, plateau - steps * step_height)
        return h, float(plateau)

    if terrain_type == "stepping_stones":
        stone_pitch = 0.65 + 0.25 * d
        gap_ratio = 0.22 + 0.22 * d
        pit_depth = -(0.18 + 0.28 * d)
        gx = np.abs(((xx + stone_pitch * 0.5) % stone_pitch) - stone_pitch * 0.5)
        gy = np.abs(((yy + stone_pitch * 0.5) % stone_pitch) - stone_pitch * 0.5)
        half_stone = stone_pitch * 0.5 * (1.0 - gap_ratio)
        on_stone = (gx <= half_stone) & (gy <= half_stone)
        on_pad = rr <= pad_radius
        h = np.where(on_stone | on_pad, 0.0, pit_depth)
        return h, 0.0

    if terrain_type == "narrow_bridge":
        bridge_half_w = max(0.32, 0.90 - 0.52 * d)
        pit_depth = -(0.25 + 0.25 * d)
        on_bridge = (np.abs(yy) <= bridge_half_w) | (np.abs(xx) <= bridge_half_w)
        on_pad = rr <= pad_radius
        h = np.where(on_bridge | on_pad, 0.0, pit_depth)
        return h, 0.0

    if terrain_type == "rough_heightfield":
        amp = 0.02 + 0.09 * d
        coarse_nx = max(4, nx // 3)
        coarse_ny = max(4, ny // 3)
        coarse = rng.uniform(-amp, amp, size=(coarse_nx, coarse_ny))
        # Bilinear upsample without scipy dependency.
        xi = np.linspace(0.0, coarse_nx - 1, nx)
        yi = np.linspace(0.0, coarse_ny - 1, ny)
        x0 = np.floor(xi).astype(int)
        y0 = np.floor(yi).astype(int)
        x1 = np.minimum(x0 + 1, coarse_nx - 1)
        y1 = np.minimum(y0 + 1, coarse_ny - 1)
        tx = (xi - x0)[:, None]
        ty = (yi - y0)[None, :]
        h = (
            (1.0 - tx) * (1.0 - ty) * coarse[np.ix_(x0, y0)]
            + tx * (1.0 - ty) * coarse[np.ix_(x1, y0)]
            + (1.0 - tx) * ty * coarse[np.ix_(x0, y1)]
            + tx * ty * coarse[np.ix_(x1, y1)]
        )
        # Smoothly blend spawn pad to flat 0.0.
        blend = np.clip((rr - pad_radius) / 0.5, 0.0, 1.0)
        h = h * blend
        return h, 0.0

    raise ValueError(
        f"Unsupported terrain_type {terrain_type!r}; expected one of {VALID_TERRAIN_TYPES}."
    )


def _heightfield_to_mesh(
    heightfield: np.ndarray,
    *,
    x_origin: float,
    y_origin: float,
    horizontal_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate an ``(nx, ny)`` heightfield into Z-up CCW vertices & faces."""
    nx, ny = heightfield.shape
    xs = x_origin + np.arange(nx, dtype=np.float64) * horizontal_scale
    ys = y_origin + np.arange(ny, dtype=np.float64) * horizontal_scale
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    vertices = np.column_stack([xx.ravel(), yy.ravel(), heightfield.ravel()]).astype(
        np.float32
    )

    ii, jj = np.meshgrid(
        np.arange(nx - 1, dtype=np.int32),
        np.arange(ny - 1, dtype=np.int32),
        indexing="ij",
    )
    v00 = (ii * ny + jj).ravel()
    v10 = ((ii + 1) * ny + jj).ravel()
    v01 = (ii * ny + (jj + 1)).ravel()
    v11 = ((ii + 1) * ny + (jj + 1)).ravel()

    # CCW winding for +Z outward normal: (v00, v10, v11) and (v00, v11, v01).
    tri_a = np.column_stack([v00, v10, v11])
    tri_b = np.column_stack([v00, v11, v01])
    triangles = np.vstack([tri_a, tri_b]).astype(np.int32)
    return vertices, triangles


def generate_locomotion_terrain(
    *,
    terrain_type: str = "curriculum_grid",
    difficulty: float = 0.6,
    tile_size_m: float = 6.0,
    num_rows: int = 3,
    num_cols: int = 4,
    horizontal_scale: float = 0.25,
    seed: int = 0,
) -> GeneratedTerrain:
    """Deterministically generate a Z-up locomotion terrain mesh and tile origins.

    Compatible directly with :class:`HeightScanner` (``vertices``, ``triangles``)
    and :class:`TerrainCurriculum` (``origins`` of shape ``(rows, cols, 3)``).
    """
    if terrain_type not in VALID_TERRAIN_TYPES:
        raise ValueError(
            f"Unsupported terrain_type {terrain_type!r}; expected one of {VALID_TERRAIN_TYPES}."
        )
    rows = int(num_rows) if terrain_type == "curriculum_grid" else 1
    cols = int(num_cols) if terrain_type == "curriculum_grid" else 1
    if rows < 1 or cols < 1:
        raise ValueError("num_rows and num_cols must be positive integers.")
    if tile_size_m < 2.0 or horizontal_scale <= 0.0:
        raise ValueError("tile_size_m must be >= 2.0 and horizontal_scale > 0.")

    rng = np.random.default_rng(int(seed))
    cells_per_tile = max(8, int(round(tile_size_m / horizontal_scale)))
    effective_tile = cells_per_tile * horizontal_scale
    total_nx = rows * cells_per_tile + 1
    total_ny = cols * cells_per_tile + 1
    full_hf = np.zeros((total_nx, total_ny), dtype=np.float64)
    origins = np.zeros((rows, cols, 3), dtype=np.float32)

    x_origin = -0.5 * rows * effective_tile
    y_origin = -0.5 * cols * effective_tile
    col_types: list[str] = []

    for c in range(cols):
        col_kind = (
            CURRICULUM_TERRAIN_SEQUENCE[c % len(CURRICULUM_TERRAIN_SEQUENCE)]
            if terrain_type == "curriculum_grid"
            else terrain_type
        )
        col_types.append(col_kind)
        for r in range(rows):
            if terrain_type == "curriculum_grid":
                row_diff = (
                    float(difficulty) * ((r + 1) / rows)
                    if rows > 1
                    else float(difficulty)
                )
            else:
                row_diff = float(difficulty)
            tile_h, pad_z = _tile_heightfield(
                col_kind,
                nx=cells_per_tile + 1,
                ny=cells_per_tile + 1,
                tile_size_m=effective_tile,
                difficulty=row_diff,
                rng=rng,
            )
            r0 = r * cells_per_tile
            c0 = c * cells_per_tile
            full_hf[r0 : r0 + cells_per_tile + 1, c0 : c0 + cells_per_tile + 1] = tile_h
            cx = x_origin + (r + 0.5) * effective_tile
            cy = y_origin + (c + 0.5) * effective_tile
            origins[r, c] = (cx, cy, pad_z)

    vertices, triangles = _heightfield_to_mesh(
        full_hf,
        x_origin=x_origin,
        y_origin=y_origin,
        horizontal_scale=horizontal_scale,
    )
    bmin = tuple(float(v) for v in vertices.min(axis=0))
    bmax = tuple(float(v) for v in vertices.max(axis=0))
    return GeneratedTerrain(
        vertices=vertices,
        triangles=triangles,
        origins=origins,
        heightfield=full_hf.astype(np.float32),
        terrain_types=tuple(col_types),
        tile_size_m=float(effective_tile),
        horizontal_scale=float(horizontal_scale),
        bounds_min=bmin,
        bounds_max=bmax,
    )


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
