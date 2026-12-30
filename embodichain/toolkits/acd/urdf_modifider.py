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

"""Generate simplified collision geometry for a URDF."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from embodichain.toolkits.acd._geometry import (
    build_watertight_convex_hull,
    fit_oriented_box,
    format_vec3,
    parse_vec3,
    read_indexed_mesh,
    read_mesh_triangles,
    rpy_to_rotation_matrix,
    write_binary_stl,
)
from embodichain.toolkits.acd._inertia import link_properties, mesh_properties
from embodichain.toolkits.acd._resources import URDFResources
from embodichain.toolkits.urdf_assembly._publication import staged_path
from embodichain.utils import configclass, logger

__all__ = [
    "CollisionOptimizationResult",
    "URDFCollisionOptimizeCfg",
    "URDFModifider",
    "generate_urdf_collision_convexes",
]


def _scale_factors(scale: Sequence[float] | np.ndarray) -> np.ndarray:
    factors = np.asarray(scale, dtype=np.float64)
    if factors.shape != (3,) or not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError("scale must contain 3 finite positive floats")
    return factors


def _patterns(value: Sequence[str]) -> tuple[str, ...]:
    patterns = (value,) if isinstance(value, str) else tuple(value)
    for pattern in patterns:
        re.compile(pattern)
    return patterns


@configclass
class URDFCollisionOptimizeCfg:
    """Options shared by the Python and command-line collision optimizers.

    Attributes:
        mode: Use CoACD, fit a single convex hull, or fit an oriented box.
        output_dir: Directory for the new URDF and generated meshes. Defaults
            to the source directory. Retained local assets use relative paths.
        max_convex_hull_num: Maximum hulls per mesh passed to CoACD.
        max_hull_vertices: Vertex budget for each single hull (at least four).
        include_links: Regex or sequence of regexes to select links. Defaults to all.
        exclude_links: Regexes taking priority over inclusion and removal.
        strip_collision_links: Remove all collisions on matching selected links.
        recompute_inertia: Recompute unit-density mass, center and inertia from
            all final collisions of links with newly generated geometry.
        scale: Positive per-axis mesh and origin scale applied before link selection.
    """

    mode: Literal["coacd", "single_hull", "obb"] = "coacd"
    output_dir: str | Path | None = None
    max_convex_hull_num: int = 16
    max_hull_vertices: int = 64
    include_links: Sequence[str] | None = None
    exclude_links: Sequence[str] = ()
    strip_collision_links: Sequence[str] = ()
    recompute_inertia: bool = False
    scale: Sequence[float] | np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate geometry limits and treat a single regex as one pattern."""
        if self.mode not in ("coacd", "single_hull", "obb"):
            raise ValueError(f"Unsupported mode {self.mode!r}")
        for name, minimum in (("max_convex_hull_num", 1), ("max_hull_vertices", 4)):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.scale is not None:
            self.scale = tuple(_scale_factors(self.scale).tolist())
        if self.include_links is not None:
            self.include_links = _patterns(self.include_links)
        self.exclude_links = _patterns(self.exclude_links)
        self.strip_collision_links = _patterns(self.strip_collision_links)


@dataclass
class CollisionOptimizationResult:
    """Summary for the converted meshes, excluding retained and stripped shapes.

    Counts refer to mesh triangles. Analytical boxes have no mesh triangles or
    hulls. Only single hulls report the largest outward plane violation in mm.
    """

    output_path: str = ""
    processed_links: list[str] = field(default_factory=list)
    stripped_links: list[str] = field(default_factory=list)
    original_faces: int = 0
    optimized_faces: int = 0
    hull_count: int = 0
    max_error_mm: float | None = None


def generate_urdf_collision_convexes(
    urdf_path: str | Path,
    output_urdf_name: str,
    max_convex_hull_num: int = 16,
    recompute_inertia: bool = False,
    scale: np.ndarray | Sequence[float] | None = None,
    *,
    cfg: URDFCollisionOptimizeCfg | None = None,
    **options: Any,
) -> CollisionOptimizationResult:
    """Generate a URDF copy and simplified collision geometry.

    Args:
        urdf_path: Source URDF file.
        output_urdf_name: Filename within the output directory.
        max_convex_hull_num: CoACD hull limit (legacy positional argument).
        recompute_inertia: Recompute inertia on links with generated collisions.
        scale: Optional three positive mesh and origin scale factors.
        cfg: Complete configuration in place of individual options.
        **options: Additional :class:`URDFCollisionOptimizeCfg` fields, such as
            ``mode``, ``output_dir``, ``max_hull_vertices`` and link filters.

    Returns:
        Saved path, changed links and geometry statistics.

    Raises:
        ValueError: Invalid options, unsafe output name or degenerate geometry.
        FileNotFoundError: Missing URDF or retained local resource.
    """
    if cfg is None:
        cfg = URDFCollisionOptimizeCfg(
            max_convex_hull_num=max_convex_hull_num,
            recompute_inertia=recompute_inertia,
            scale=scale,
            **options,
        )
    elif options or max_convex_hull_num != 16 or recompute_inertia or scale is not None:
        raise ValueError("Use cfg or individual collision options, not both")
    modifier = URDFModifider(urdf_path, cfg=cfg)
    modifier._resources.output_path(output_urdf_name)
    modifier.decompose_collisions()
    return modifier.save_urdf(output_urdf_name)


class URDFModifider:
    """Edit collision geometry in memory before saving the modified URDF."""

    def __init__(
        self,
        urdf_path: str | Path,
        cfg: URDFCollisionOptimizeCfg | None = None,
        **kwargs: Any,
    ) -> None:
        if cfg is not None and kwargs:
            raise ValueError("Use cfg or individual collision options, not both")
        self.cfg = cfg.copy() if cfg is not None else URDFCollisionOptimizeCfg(**kwargs)
        self.cfg.validate()
        source = Path(urdf_path).resolve(strict=True)
        output = (
            Path(self.cfg.output_dir).resolve()
            if self.cfg.output_dir is not None
            else source.parent
        )
        self.urdf = ET.parse(source)
        self.root = self.urdf.getroot()
        self._resources = URDFResources(source, output, self.root)
        self._collision_dir = "col" if self.cfg.output_dir is not None else "Collision"
        self._result = CollisionOptimizationResult()

        # Public attributes used by legacy callers.
        self.urdf_path = str(source)
        self.urdf_dir = str(source.parent)
        self.output_dir = str(output)
        self.max_convex_hull_num = self.cfg.max_convex_hull_num
        self.recompute_inertia = self.cfg.recompute_inertia
        self.scale = self.cfg.scale

    def decompose_collisions(self) -> None:
        """Apply global mesh scaling, then optimize the selected links."""
        self._result = CollisionOptimizationResult()
        if self.scale is not None:
            self.scale_urdf(self.scale)
        for link in self.root.findall("link"):
            self.decomposite_link_collision(link.get("name", ""), link)

    def decomposite_link_collision(self, link_name: str, link: ET.Element) -> None:
        """Process the selected link and recompute inertia only after conversion.

        Args:
            link_name: Name used for regex matching.
            link: Link element in the URDF.
        """

        def matches(patterns: Sequence[str]) -> bool:
            return any(re.search(pattern, link_name) for pattern in patterns)

        if matches(self.cfg.exclude_links) or (
            self.cfg.include_links is not None and not matches(self.cfg.include_links)
        ):
            return
        collisions = link.findall("collision")
        if matches(self.cfg.strip_collision_links):
            for elem in collisions:
                link.remove(elem)
            if collisions:
                self._result.stripped_links.append(link_name)
            return

        if self.cfg.mode == "coacd":
            converted = self._decompose_coacd(link_name, link)
        else:
            converted = self._fit_collision(link_name, link, collisions)
        if converted:
            self._result.processed_links.append(link_name)
            if self.recompute_inertia:
                self.recompute_link_inertia(link)

    def _fit_collision(
        self, name: str, link: ET.Element, collisions: list[ET.Element]
    ) -> bool:
        vertices = []
        fitted = []
        for elem in collisions or link.findall("visual"):
            mesh = elem.find("./geometry/mesh")
            if mesh is None:
                continue
            path = self._resources.resolve(mesh)
            if path is None:
                continue
            triangles = read_mesh_triangles(path)
            points = triangles.reshape(-1, 3)
            if mesh.get("scale"):
                points = points * parse_vec3(mesh.get("scale"))
            origin = elem.find("origin")
            if origin is not None:
                rotation = rpy_to_rotation_matrix(parse_vec3(origin.get("rpy")))
                points = points @ rotation.T + parse_vec3(origin.get("xyz"))
            vertices.append(points)
            fitted.append(elem)

        if not fitted:
            return False
        points = np.vstack(vertices)
        new_col = ET.Element("collision")
        origin = ET.SubElement(new_col, "origin")
        geometry = ET.SubElement(new_col, "geometry")
        if self.cfg.mode == "single_hull":
            verts, triangles, error = build_watertight_convex_hull(
                points,
                max_vertices=self.cfg.max_hull_vertices,
            )
            stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or "link"
            asset = self._resources.publish_mesh(
                self._collision_dir,
                f"{stem}.stl",
                lambda path: write_binary_stl(path, verts, triangles),
            )
            origin.attrib.update(xyz="0 0 0", rpy="0 0 0")
            self._resources.bind(ET.SubElement(geometry, "mesh"), asset)
            self._result.optimized_faces += len(triangles)
            self._result.hull_count += 1
            self._result.max_error_mm = max(self._result.max_error_mm or 0.0, error)
        else:
            center, rpy, extents = fit_oriented_box(points)
            origin.attrib.update(xyz=format_vec3(center), rpy=format_vec3(rpy))
            ET.SubElement(geometry, "box", size=format_vec3(extents))

        # Only replace meshes contributing to the fit. Keep primitives and URIs.
        if collisions:
            for elem in fitted:
                link.remove(elem)
        link.append(new_col)
        self._result.original_faces += len(points) // 3
        return True

    def _decompose_coacd(self, name: str, link: ET.Element) -> bool:
        collision = link.find("collision")
        source = link.find("visual") if collision is None else collision
        mesh_elem = source.find("./geometry/mesh") if source is not None else None
        if mesh_elem is None:
            return False
        path = self._resources.resolve(mesh_elem)
        if path is None:
            logger.log_warning(f"Missing mesh for {name}: {mesh_elem.get('filename')}")
            return False

        import open3d as o3d
        from dexsim.kit.meshproc.convex_decomposition import convex_decomposition_coacd
        from dexsim.kit.meshproc.utility import mesh_list_to_file

        # Open3D's tensor reader returns an empty mesh for Collada visuals.
        if path.suffix.lower() == ".dae":
            vertices, faces = read_indexed_mesh(path)
            mesh = o3d.t.geometry.TriangleMesh(
                o3d.core.Tensor(vertices), o3d.core.Tensor(faces)
            )
        else:
            mesh = o3d.t.io.read_triangle_mesh(str(path))
        if "indices" not in mesh.triangle or len(mesh.triangle["indices"]) == 0:
            raise ValueError(f"No triangles for CoACD on link {name!r}: {path}")
        success, hulls = convex_decomposition_coacd(
            mesh, max_convex_hull_num=self.max_convex_hull_num
        )
        if success is False or not hulls:
            raise ValueError(f"CoACD could not decompose the mesh for {name}")
        asset = self._resources.publish_mesh(
            self._collision_dir,
            f"{path.stem}_auto_convex.obj",
            lambda dest: mesh_list_to_file(save_path=str(dest), mesh_list=hulls),
        )
        if collision is None:
            collision = ET.SubElement(link, "collision")
            origin = source.find("origin")
            attrs = (
                dict(origin.attrib)
                if origin is not None
                else {"xyz": "0 0 0", "rpy": "0 0 0"}
            )
            ET.SubElement(collision, "origin", attrs)
            mesh_elem = ET.SubElement(
                ET.SubElement(collision, "geometry"), "mesh", dict(mesh_elem.attrib)
            )
        self._resources.bind(mesh_elem, asset)
        self._result.original_faces += len(mesh.triangle["indices"])
        self._result.optimized_faces += sum(len(m.triangle["indices"]) for m in hulls)
        self._result.hull_count += len(hulls)
        return True

    def recompute_link_inertia(self, link: ET.Element) -> None:
        """Recompute unit-density inertial properties from the final collisions.

        Args:
            link: Link whose mesh and primitive collisions contribute to the inertia.
        """
        properties = link_properties(link, self._resources)
        if properties is None:
            return
        mass, com, inertia = properties
        inertial = link.find("inertial")
        if inertial is None:
            inertial = ET.SubElement(link, "inertial")
        mass_elem = inertial.find("mass")
        if mass_elem is None:
            mass_elem = ET.SubElement(inertial, "mass")
        mass_elem.set("value", str(mass))
        origin_elem = inertial.find("origin")
        if origin_elem is None:
            origin_elem = ET.SubElement(inertial, "origin")
        origin_elem.set("xyz", f"{com[0]} {com[1]} {com[2]}")
        origin_elem.set("rpy", "0 0 0")
        inertia_elem = inertial.find("inertia")
        if inertia_elem is None:
            inertia_elem = ET.SubElement(inertial, "inertia")
        for attr, value in zip(
            ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"),
            inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
        ):
            inertia_elem.set(attr, str(value))

    @staticmethod
    def compute_inertia_from_mesh(
        mesh_path: str,
        density: float = 1.0,
    ) -> tuple[float | None, np.ndarray | None, list[float] | None]:
        """Compute mass, center of mass, and inertia tensor from a mesh file.

        Args:
            mesh_path: Local mesh filename.
            density: Uniform mass density.

        Returns:
            Mass, center of mass, and components xx, yy, zz, xy, xz, yz.
        """
        properties = mesh_properties(Path(mesh_path), density)
        if properties is None:
            return None, None, None
        mass, center, tensor = properties
        return mass, center, tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]].tolist()

    def has_mesh(self, colli_visual: ET.Element | None) -> bool:
        """Return True when ``colli_visual`` references an existing mesh file."""
        if colli_visual is None:
            return False
        mesh = colli_visual.find("./geometry/mesh")
        return mesh is not None and self._resources.resolve(mesh) is not None

    def scale_urdf(self, scale: Sequence[float]) -> None:
        """Scale URDF inertial, visual, collision meshes, origins, and prismatic limits.

        Args:
            scale: Per-axis scale factors ``[scale_x, scale_y, scale_z]``.
        """
        import trimesh

        factors = _scale_factors(scale)
        scaled: dict[tuple[str, Path], Path] = {}
        for link in self.root.findall("link"):
            mass_elem = link.find("./inertial/mass")
            if mass_elem is not None:
                mass = float(mass_elem.get("value", "1.0"))
                mass_elem.set("value", str(mass * np.prod(factors)))
            for tag in ("inertial", "visual", "collision"):
                for elem in link.findall(tag):
                    origin = elem.find("origin")
                    if origin is not None:
                        origin.set(
                            "xyz", format_vec3(factors * parse_vec3(origin.get("xyz")))
                        )
                    mesh_elem = elem.find("./geometry/mesh")
                    if mesh_elem is None:
                        continue
                    path = self._resources.resolve(mesh_elem)
                    if path is None:
                        continue
                    key = (tag, path)
                    if key not in scaled:
                        mesh = trimesh.load(str(path), process=False)
                        mesh.apply_scale(factors)
                        visual = tag == "visual"
                        prefix = "visual" if visual else "colli"
                        folder = self._resources.scale_directory(
                            f"{prefix}_{path.stem}"
                        )
                        target = folder / (
                            "scaled.obj" if visual else f"scaled_{path.stem}.obj"
                        )
                        mesh.export(str(target))
                        scaled[key] = target
                    self._resources.bind(mesh_elem, scaled[key])

        for joint in self.root.findall("joint"):
            origin_elem = joint.find("origin")
            if origin_elem is not None:
                origin_elem.set(
                    "xyz", format_vec3(factors * parse_vec3(origin_elem.get("xyz")))
                )
            if joint.get("type") == "prismatic":
                limit_elem = joint.find("limit")
                if limit_elem is not None:
                    lower = float(limit_elem.get("lower", "0.0"))
                    upper = float(limit_elem.get("upper", "0.0"))
                    limit_elem.set("lower", str(lower * float(scale[0])))
                    limit_elem.set("upper", str(upper * float(scale[0])))

    def save_urdf(self, output_urdf_name: str) -> CollisionOptimizationResult:
        """Publish a complete URDF with resources relative to its destination.

        Args:
            output_urdf_name: Filename within the configured output directory.

        Returns:
            Path and conversion statistics for this URDF.
        """
        output_path = self._resources.output_path(output_urdf_name)
        self._resources.rebase_retained(self.root)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ET.indent(self.urdf, space="  ")
        with staged_path(output_path) as temporary:
            self.urdf.write(temporary, encoding="utf-8", xml_declaration=True)
        return replace(self._result, output_path=str(output_path))


if __name__ == "__main__":
    from embodichain.toolkits.acd.cli import main

    main()
