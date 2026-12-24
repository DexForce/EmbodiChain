# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Lightweight mesh I/O, watertight convex hull, and OBB helpers for URDF ACD."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

__all__ = [
    "build_watertight_convex_hull",
    "check_closed_manifold",
    "fit_oriented_box",
    "format_vec3",
    "parse_vec3",
    "read_mesh_triangles",
    "rotation_matrix_to_rpy",
    "rpy_to_rotation_matrix",
    "write_binary_stl",
]


def parse_vec3(text: str | None) -> tuple[float, float, float]:
    """Parse a whitespace-separated 3-vector string from URDF XML."""
    if not text:
        return (0.0, 0.0, 0.0)
    vals = [float(x) for x in text.split()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 numeric components, got {text!r}")
    return (vals[0], vals[1], vals[2])


def format_vec3(vec: np.ndarray | tuple[float, float, float]) -> str:
    """Format a 3-vector cleanly for URDF XML attributes."""
    return " ".join(f"{float(v):.8g}" for v in vec)


def rpy_to_rotation_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    """Convert URDF fixed-axis XYZ roll-pitch-yaw (radians) to a 3x3 matrix."""
    rx, ry, rz = rpy
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rot_z @ rot_y @ rot_x


def rotation_matrix_to_rpy(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix to URDF fixed-axis roll-pitch-yaw."""
    sy = math.sqrt(float(rot[0, 0] ** 2 + rot[1, 0] ** 2))
    if sy > 1e-9:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll = math.atan2(float(-rot[1, 2]), float(rot[1, 1]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


def _read_stl_triangles(path: Path) -> np.ndarray:
    """Read binary or ASCII STL into an ``(N, 3, 3)`` float64 triangle array."""
    raw = path.read_bytes()
    if len(raw) >= 84:
        tri_count = struct.unpack_from("<I", raw, 80)[0]
        if 84 + tri_count * 50 == len(raw):
            dt = np.dtype(
                [
                    ("normal", "<f4", (3,)),
                    ("verts", "<f4", (3, 3)),
                    ("attr", "<u2"),
                ]
            )
            arr = np.frombuffer(raw, dtype=dt, count=tri_count, offset=84)
            return np.asarray(arr["verts"], dtype=np.float64)

    verts: list[tuple[float, float, float]] = []
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if len(verts) < 3 or len(verts) % 3 != 0:
        raise ValueError(f"Failed to parse STL triangles from {path}")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def read_mesh_triangles(path: Path) -> np.ndarray:
    """Read triangles from STL (pure NumPy) or OBJ/PLY/DAE (via trimesh fallback)."""
    suffix = path.suffix.lower()
    if suffix == ".stl":
        return _read_stl_triangles(path)

    import trimesh

    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError(f"Mesh scene {path} contains no geometry.")
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    verts = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    if len(faces) == 0:
        raise ValueError(f"Mesh {path} contains no faces.")
    return verts[faces]


def write_binary_stl(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write an indexed triangle mesh ``(V, 3)``, ``(F, 3)`` as binary STL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tris = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norms > 1e-12, normals / np.maximum(norms, 1e-12), 0.0)

    header = b"EmbodiChain watertight convex collision STL".ljust(80, b"\x00")[:80]
    dt = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("verts", "<f4", (3, 3)),
            ("attr", "<u2"),
        ]
    )
    records = np.zeros(len(tris), dtype=dt)
    records["normal"] = normals.astype(np.float32)
    records["verts"] = tris.astype(np.float32)
    records["attr"] = 0
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", len(tris)))
        fh.write(records.tobytes())


def _orient_outward_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Ensure every convex-hull triangle winds outward relative to the centroid."""
    centroid = np.mean(vertices, axis=0)
    oriented = np.asarray(faces, dtype=np.int64).copy()
    v0 = vertices[oriented[:, 0]]
    v1 = vertices[oriented[:, 1]]
    v2 = vertices[oriented[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    to_face = (v0 + v1 + v2) / 3.0 - centroid
    flip = np.sum(normals * to_face, axis=1) < 0.0
    oriented[flip] = oriented[flip][:, [0, 2, 1]]
    return oriented


def check_closed_manifold(faces: np.ndarray) -> bool:
    """Return True when every undirected edge is shared by exactly two triangles."""
    if len(faces) < 4:
        return False
    edge_counts: dict[tuple[int, int], int] = {}
    for a, b, c in faces.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    return bool(edge_counts) and all(cnt == 2 for cnt in edge_counts.values())


def build_watertight_convex_hull(
    vertices: np.ndarray,
    *,
    max_vertices: int = 64,
    tol_m: float = 1.5e-4,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Build a compact watertight convex hull via farthest-violation refinement.

    Args:
        vertices: Input point cloud of shape ``(N, 3)`` in metres.
        max_vertices: Maximum number of hull vertices (at least 4).
        tol_m: Early-stopping maximum outside-violation tolerance in metres.

    Returns:
        Tuple ``(hull_vertices, hull_faces, max_outside_error_mm, is_watertight)``.
    """
    from scipy.spatial import ConvexHull

    if max_vertices < 4:
        raise ValueError(f"max_vertices must be >= 4, got {max_vertices}")

    pts = np.unique(
        np.round(np.asarray(vertices, dtype=np.float64), decimals=7), axis=0
    )
    if len(pts) < 4:
        raise ValueError(
            f"Convex hull requires at least 4 unique vertices, got {len(pts)}"
        )

    dirs = np.array(
        [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
            [1, 1, 1],
            [1, 1, -1],
            [1, -1, 1],
            [1, -1, -1],
            [-1, 1, 1],
            [-1, 1, -1],
            [-1, -1, 1],
            [-1, -1, -1],
        ],
        dtype=np.float64,
    )
    seed_idx = np.unique(np.argmax(pts @ dirs.T, axis=0))
    if len(seed_idx) > max_vertices:
        ordered_seeds: list[int] = []
        for idx in np.argmax(pts @ dirs.T, axis=0).tolist():
            if idx not in ordered_seeds:
                ordered_seeds.append(idx)
            if len(ordered_seeds) >= max_vertices:
                break
        seed_idx = np.array(sorted(ordered_seeds), dtype=np.int64)
    if len(seed_idx) < 4:
        seed_list = seed_idx.tolist()
        for cand in range(len(pts)):
            if cand not in seed_list:
                seed_list.append(cand)
            if len(seed_list) >= 4:
                break
        seed_idx = np.array(sorted(seed_list), dtype=np.int64)
    kept = pts[seed_idx].copy()
    hull = ConvexHull(kept, qhull_options="QJ")

    while len(kept) < max_vertices:
        signed = (pts @ hull.equations[:, :3].T) + hull.equations[:, 3]
        worst_per_v = np.max(signed, axis=1)
        best_i = int(np.argmax(worst_per_v))
        if float(worst_per_v[best_i]) <= tol_m:
            break
        if float(np.min(np.linalg.norm(kept - pts[best_i], axis=1))) < 1e-12:
            break
        kept = np.vstack([kept, pts[best_i]])
        hull = ConvexHull(kept, qhull_options="QJ")

    uniq, inv = np.unique(hull.simplices, return_inverse=True)
    hull_verts = kept[uniq]
    hull_faces = _orient_outward_faces(hull_verts, inv.reshape(-1, 3))
    signed_final = (pts @ hull.equations[:, :3].T) + hull.equations[:, 3]
    max_outside_mm = max(0.0, float(np.max(np.max(signed_final, axis=1))) * 1000.0)
    watertight = check_closed_manifold(hull_faces)
    return hull_verts, hull_faces, max_outside_mm, watertight


def fit_oriented_box(
    vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a PCA-oriented bounding box ``(center, rpy_rad, extents)`` in NumPy."""
    raw = np.asarray(vertices, dtype=np.float64)
    if len(raw) == 0:
        raise ValueError("Cannot fit an oriented box to an empty point set.")
    pts = np.unique(np.round(raw, decimals=7), axis=0)
    mean = np.mean(pts, axis=0)
    centered = pts - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    rot = vt.T
    if np.linalg.det(rot) < 0.0:
        rot[:, 2] *= -1.0
    local = centered @ rot
    lo = np.min(local, axis=0)
    hi = np.max(local, axis=0)
    extents = np.maximum(hi - lo, 1e-4)
    center = mean + rot @ (0.5 * (lo + hi))
    rpy = rotation_matrix_to_rpy(rot)
    return center, rpy, extents
