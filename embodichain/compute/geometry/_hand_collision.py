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

"""Link-local convex components and original triangle surfaces for hand queries."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

if TYPE_CHECKING:
    import coal
    import trimesh

__all__: list[str] = []


def _convex(vertices: np.ndarray) -> coal.Convex:
    import coal

    points = coal.StdVec_Vec3s()
    for point in vertices:
        points.append(point)
    return coal.Convex.convexHull(points, True, "Qt")


def _bvh(mesh: trimesh.Trimesh) -> coal.BVHModelOBBRSS:
    import coal

    model = coal.BVHModelOBBRSS()
    if (
        model.beginModel(len(mesh.faces), len(mesh.vertices))
        or model.addVertices(np.ascontiguousarray(mesh.vertices, dtype=np.float64))
        or model.addTriangles(np.ascontiguousarray(mesh.faces, dtype=np.int64))
        or model.endModel()
    ):
        raise ValueError("Failed to build collision triangle BVH")
    return model


def _split_largest(parts: list[np.ndarray]) -> None:
    """Bisect a convex piece through its longest extent, preserving its union."""
    largest = max(range(len(parts)), key=lambda i: ConvexHull(parts[i]).volume)
    v = parts.pop(largest)
    axis = np.ptp(v, axis=0).argmax()
    d = v[:, axis] - (v[:, axis].min() + v[:, axis].max()) / 2
    faces = ConvexHull(v).simplices
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    i, j = edges.T
    crosses = (d[i] < 0) & (d[j] > 0) | (d[i] > 0) & (d[j] < 0)
    i, j = i[crosses], j[crosses]
    t = (d[i] / (d[i] - d[j]))[:, None]
    cut = v[i] + t * (v[j] - v[i])
    for keep in (d <= 0, d >= 0):
        half = np.vstack([v[keep], cut])
        parts.append(half[ConvexHull(half).vertices])


def _mesh_hulls(mesh: trimesh.Trimesh, hull_count: int) -> list[np.ndarray]:
    import trimesh

    # STL repeats each triangle's vertices. Avoid welding OBJ hulls that already
    # have separate closed topology, even if their boundaries happen to touch.
    if not mesh.is_watertight:
        mesh.merge_vertices(merge_norm=True, merge_tex=True)
    if not mesh.is_watertight:
        raise ValueError("Collision mesh must contain closed solids.")

    hulls = []
    concave = []
    for part in mesh.split(only_watertight=False, repair=False):
        if not part.is_winding_consistent or part.volume < 0:
            part.fix_normals()
        v = np.asarray(part.vertices)
        hull = ConvexHull(v)
        # Some exported hulls have up to 0.064% volume deficit from rounding
        # and triangulation. Preserve each such component as one convex solid.
        if part.volume >= 0.999 * hull.volume:
            hulls.append(v[hull.vertices])
        else:
            concave.append(part)

    if concave:
        import coacd

        source = trimesh.util.concatenate(concave)
        parts = coacd.run_coacd(
            coacd.Mesh(source.vertices, source.faces),
            threshold=0.025,
            max_convex_hull=hull_count,
            seed=0,
        )
        if not 1 <= len(parts) <= hull_count:
            raise ValueError(
                f"CoACD returned {len(parts)} parts for requested {hull_count}"
            )
        # The native solver may emit its completed hulls in parallel order.
        generated = [v[ConvexHull(v).vertices] for v, _ in parts]
        # CoACD treats the count as a cap. Preserve its shape exactly when it
        # needs fewer hulls, while honoring the requested output count.
        while len(generated) < hull_count:
            _split_largest(generated)
        hulls.extend(sorted(generated, key=lambda v: tuple(v.mean(axis=0))))
    return hulls


def _collision_mesh(
    collision: ET.Element, directory: Path
) -> tuple[trimesh.Trimesh, np.ndarray]:
    import trimesh
    from ._urdf_geometry import _load_collision_geometry, _origin_transform

    shape = collision.find("geometry/*")
    if shape is None:
        raise ValueError("Missing URDF collision geometry")
    if shape.tag in ("mesh", "box"):
        v, f, origin, _ = _load_collision_geometry(collision, directory)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
        if mesh.is_empty or not np.isfinite(v).all() or np.any(np.ptp(v, axis=0) == 0):
            raise ValueError("Empty, nonfinite or degenerate hand collision mesh")
        return mesh, origin
    # The same tessellation is used for proxy construction and final witnesses.
    origin = _origin_transform(collision.find("origin"))
    radius = float(shape.get("radius", "nan"))
    if np.isfinite(radius) and radius > 0:
        if shape.tag == "sphere":
            return trimesh.creation.icosphere(subdivisions=3, radius=radius), origin
        if shape.tag == "cylinder":
            height = float(shape.attrib["length"])
            if np.isfinite(height) and height > 0:
                return (
                    trimesh.creation.cylinder(
                        radius=radius, height=height, sections=64
                    ),
                    origin,
                )
    raise ValueError(
        f"Invalid or unsupported collision shape: {shape.tag} {shape.attrib}"
    )


def _load_hand(
    urdf: Path, hull_count: int
) -> tuple[dict[str, list[np.ndarray]], dict[str, trimesh.Trimesh]]:
    """Preserve collision order, separating untouched triangles from proxies."""
    import trimesh

    if type(hull_count) is not int or hull_count < 1:
        raise ValueError("max_hulls must be a positive integer")
    parts, surfaces = {}, {}
    for link in ET.parse(urdf).findall("link"):
        hulls, meshes = [], []
        for collision in link.findall("collision"):
            mesh, origin = _collision_mesh(collision, urdf.parent)
            for v in _mesh_hulls(mesh, hull_count):
                hulls.append(v @ origin[:3, :3].T + origin[:3, 3])
            meshes.append(mesh.apply_transform(origin))
        if meshes:
            name = link.attrib["name"]
            parts[name] = hulls
            surfaces[name] = trimesh.util.concatenate(meshes)
    if not parts:
        raise ValueError(f"No collision geometry in {urdf}")
    return parts, surfaces
