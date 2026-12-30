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
from itertools import product
from pathlib import Path

import numpy as np

__all__ = [
    "build_watertight_convex_hull",
    "check_closed_manifold",
    "fit_oriented_box",
    "format_vec3",
    "parse_vec3",
    "read_indexed_mesh",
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
    if len(vals) != 3 or not all(math.isfinite(v) for v in vals):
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


_STL_TRIANGLE = np.dtype(
    [("normal", "<f4", (3,)), ("verts", "<f4", (3, 3)), ("attr", "<u2")]
)


def _read_stl_triangles(path: Path) -> np.ndarray:
    """Read binary or ASCII STL into an ``(N, 3, 3)`` float64 triangle array."""
    raw = path.read_bytes()
    if len(raw) >= 84:
        tri_count = struct.unpack_from("<I", raw, 80)[0]
        if 84 + tri_count * _STL_TRIANGLE.itemsize == len(raw):
            if not tri_count:
                raise ValueError(f"Mesh {path} contains no faces.")
            arr = np.frombuffer(raw, dtype=_STL_TRIANGLE, offset=84)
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
    if path.suffix.lower() == ".stl":
        return _read_stl_triangles(path)
    vertices, faces = read_indexed_mesh(path)
    return vertices[faces]


def read_indexed_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read vertices and triangle indices, applying scene transforms."""
    import trimesh

    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError(f"Mesh scene {path} contains no geometry.")
        loaded = loaded.to_geometry()
    verts = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    if len(faces) == 0:
        raise ValueError(f"Mesh {path} contains no faces.")
    return verts, faces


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
    records = np.zeros(len(tris), dtype=_STL_TRIANGLE)
    records["normal"] = normals.astype(np.float32)
    records["verts"] = tris.astype(np.float32)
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


def _tetrahedron_indices(points: np.ndarray) -> list[int]:
    """Pick independent extremes when the directional seeds lie in a plane."""
    delta = points - points[0]
    b = int(np.argmax(np.einsum("ij,ij->i", delta, delta)))
    cross = np.cross(delta[b], delta)
    c = int(np.argmax(np.einsum("ij,ij->i", cross, cross)))
    d = int(np.argmax(np.abs(delta @ cross[c])))
    indices = [0, b, c, d]
    if np.linalg.matrix_rank(delta[indices[1:]]) < 3:
        raise ValueError("A solid convex hull requires non-coplanar vertices.")
    return indices


def _worst_violation(points: np.ndarray, equations: np.ndarray) -> tuple[int, float]:
    """Reduce signed distances in blocks, bounding the point/face array to 8 MiB."""
    block_size = max(1, (8 << 20) // (points.itemsize * len(equations)))
    worst_index, worst = 0, -math.inf
    for start in range(0, len(points), block_size):
        signed = points[start : start + block_size] @ equations[:, :3].T
        signed += equations[:, 3]
        idx = int(np.argmax(signed))
        value = float(signed.flat[idx])
        if value > worst:
            worst_index, worst = start + idx // len(equations), value
        del signed
    return worst_index, worst


def build_watertight_convex_hull(
    vertices: np.ndarray,
    *,
    max_vertices: int = 64,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build a compact watertight convex hull via farthest-violation refinement.

    Args:
        vertices: Input point cloud of shape ``(N, 3)`` in metres.
        max_vertices: Maximum number of hull vertices (at least 4).

    Returns:
        Hull vertices, outward triangles and maximum plane violation in mm.
    """
    from scipy.spatial import ConvexHull, QhullError

    if max_vertices < 4:
        raise ValueError(f"max_vertices must be >= 4, got {max_vertices}")

    # Fit at the precision of the binary STL so distinct seeds survive export.
    pts = np.unique(np.asarray(vertices, dtype=np.float32), axis=0).astype(np.float64)
    if len(pts) < 4 or not np.isfinite(pts).all():
        raise ValueError("Convex hull requires at least four finite, unique vertices.")

    axes = np.eye(3)
    dirs = np.vstack((axes, -axes, list(product((-1, 1), repeat=3))))
    extremes = np.argmax(pts @ dirs.T, axis=0).tolist()
    seed = list(dict.fromkeys(extremes))[:max_vertices]
    if len(seed) < 4 or np.linalg.matrix_rank(pts[seed] - pts[seed[0]]) < 3:
        seed = list(dict.fromkeys(_tetrahedron_indices(pts) + seed))[:max_vertices]
    kept = pts[sorted(seed)]
    while True:
        # Joggling can produce a closed topology for a zero-volume point set.
        # Fit the actual coordinates that will be used to construct the STL.
        try:
            hull = ConvexHull(kept)
        except QhullError as exc:
            raise ValueError(
                "Cannot construct a non-degenerate 3D convex hull."
            ) from exc
        best_i, violation = _worst_violation(pts, hull.equations)
        # Stop once the worst face-plane deviation falls below 0.15 mm.
        if len(kept) >= max_vertices or violation <= 1.5e-4:
            break
        if np.any(np.all(kept == pts[best_i], axis=1)):
            break
        kept = np.vstack([kept, pts[best_i]])

    uniq, inv = np.unique(hull.simplices, return_inverse=True)
    hull_verts = kept[uniq]
    hull_faces = _orient_outward_faces(hull_verts, inv.reshape(-1, 3))
    max_outside_mm = max(0.0, violation * 1000.0)
    if not check_closed_manifold(hull_faces) or hull.volume <= 0:
        raise ValueError("Convex hull must enclose a positive volume.")
    return hull_verts, hull_faces, max_outside_mm


def fit_oriented_box(
    vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a PCA-oriented bounding box ``(center, rpy_rad, extents)`` in NumPy."""
    pts = np.unique(np.asarray(vertices, dtype=np.float64), axis=0)
    if len(pts) < 3 or not np.isfinite(pts).all():
        raise ValueError(
            "An oriented box requires at least three finite, unique vertices."
        )
    mean = np.mean(pts, axis=0)
    centered = pts - mean
    # Diagonalize the 3x3 scatter matrix. Symmetric shapes can have arbitrary
    # principal axes, so prefer the link axes when they give a tighter box.
    _, rot = np.linalg.eigh(centered.T @ centered)
    if np.linalg.det(rot) < 0.0:
        rot[:, 2] *= -1.0
    local = centered @ rot
    if np.prod(np.ptp(centered, axis=0)) < np.prod(np.ptp(local, axis=0)):
        rot, local = np.eye(3), centered
    lo = np.min(local, axis=0)
    hi = np.max(local, axis=0)
    extents = np.maximum(hi - lo, 1e-4)
    center = mean + rot @ (0.5 * (lo + hi))
    rpy = rotation_matrix_to_rpy(rot)
    return center, rpy, extents
