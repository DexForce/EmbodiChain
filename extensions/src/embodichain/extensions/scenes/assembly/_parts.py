# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Pure trimesh/numpy parametric precision assembly hardware generators (Z-up)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = [
    "VALID_HOLE_SHAPES",
    "build_fixture_plate_mesh",
    "build_hex_block_mesh",
    "build_locator_pin_mesh",
    "build_peg_mesh",
    "build_sleeve_mesh",
]

VALID_HOLE_SHAPES: tuple[str, ...] = ("round", "square", "hex")


def _cross_section_ring(shape: str, radius_m: float) -> list[tuple[float, float]]:
    """Return a CCW 2D polygon ring centered at (0, 0) for ``shape``."""
    if shape not in VALID_HOLE_SHAPES:
        raise ValueError(
            f"Unsupported hole_shape {shape!r}; expected one of {VALID_HOLE_SHAPES}."
        )
    if radius_m <= 0.0:
        raise ValueError("radius_m must be positive.")
    if shape == "square":
        r = float(radius_m)
        return [(-r, -r), (r, -r), (r, r), (-r, r)]
    sides = 32 if shape == "round" else 6
    return [
        (
            float(radius_m * math.cos(2.0 * math.pi * idx / sides)),
            float(radius_m * math.sin(2.0 * math.pi * idx / sides)),
        )
        for idx in range(sides)
    ]


def _mesh_arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    return verts, faces


def build_fixture_plate_mesh(
    *,
    hole_shape: str = "round",
    peg_radius_m: float = 0.015,
    clearance_mm: float = 2.0,
    plate_size_m: tuple[float, float] = (0.18, 0.18),
    base_thickness_m: float = 0.012,
    wall_height_m: float = 0.036,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a watertight Z-up fixture plate with a parametric blind socket.

    The plate rests at ``Z = 0`` with total height ``base_thickness_m + wall_height_m``.
    The cavity opening has exact radial clearance ``clearance_mm`` relative to
    ``peg_radius_m`` so ``triangle_mesh`` collision accepts the matching peg.
    """
    import trimesh
    from shapely.geometry import Polygon

    if clearance_mm < 0.2 or clearance_mm > 15.0:
        raise ValueError("clearance_mm must be between 0.2 and 15.0 mm.")
    hole_radius = float(peg_radius_m) + float(clearance_mm) * 1e-3
    hx = float(plate_size_m[0]) * 0.5
    hy = float(plate_size_m[1]) * 0.5
    if hole_radius >= min(hx, hy) - 0.015:
        raise ValueError("Socket radius exceeds fixture plate margin.")

    outer_ring = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    inner_ring = list(reversed(_cross_section_ring(hole_shape, hole_radius)))

    # 1. Solid bottom floor slab from Z=0 to Z=base_thickness_m.
    base_slab = trimesh.creation.box(
        extents=[plate_size_m[0], plate_size_m[1], base_thickness_m]
    )
    base_slab.apply_translation([0.0, 0.0, base_thickness_m * 0.5])

    # 2. Hollow upper collar extruded from Z=base_thickness_m to top.
    ring_poly = Polygon(outer_ring, holes=[inner_ring])
    wall_mesh = trimesh.creation.extrude_polygon(ring_poly, height=wall_height_m)
    wall_mesh.apply_translation([0.0, 0.0, base_thickness_m])

    combined = trimesh.util.concatenate([base_slab, wall_mesh])
    return _mesh_arrays(combined)


def build_peg_mesh(
    *,
    hole_shape: str = "round",
    peg_radius_m: float = 0.015,
    peg_height_m: float = 0.072,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a Z-up precision peg matching ``hole_shape`` resting on ``Z = 0``."""
    import trimesh
    from shapely.geometry import Polygon

    ring = _cross_section_ring(hole_shape, peg_radius_m)
    shaft = trimesh.creation.extrude_polygon(Polygon(ring), height=peg_height_m)
    return _mesh_arrays(shaft)


def build_locator_pin_mesh(
    *, radius_m: float = 0.011, height_m: float = 0.056
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a Z-up cylindrical locator pin resting on ``Z = 0``."""
    import trimesh

    pin = trimesh.creation.cylinder(
        radius=float(radius_m), height=float(height_m), sections=24
    )
    pin.apply_translation([0.0, 0.0, float(height_m) * 0.5])
    return _mesh_arrays(pin)


def build_hex_block_mesh(
    *, radius_m: float = 0.022, height_m: float = 0.032
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a Z-up machined hexagonal block resting on ``Z = 0``."""
    import trimesh
    from shapely.geometry import Polygon

    ring = _cross_section_ring("hex", radius_m)
    block = trimesh.creation.extrude_polygon(Polygon(ring), height=float(height_m))
    return _mesh_arrays(block)


def build_sleeve_mesh(
    *, outer_radius_m: float = 0.019, height_m: float = 0.044
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a Z-up cylindrical bushing/sleeve resting on ``Z = 0``."""
    import trimesh

    sleeve = trimesh.creation.cylinder(
        radius=float(outer_radius_m), height=float(height_m), sections=24
    )
    sleeve.apply_translation([0.0, 0.0, float(height_m) * 0.5])
    return _mesh_arrays(sleeve)
