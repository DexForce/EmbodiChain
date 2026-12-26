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

"""URDF collision mesh decomposition, lightweight convex/OBB optimization, and audit."""

from __future__ import annotations

import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from embodichain.toolkits.acd._geometry import (
    build_watertight_convex_hull,
    fit_oriented_box,
    format_vec3,
    parse_vec3,
    read_mesh_triangles,
    rpy_to_rotation_matrix,
    write_binary_stl,
)
from embodichain.utils import logger
from embodichain.utils.configclass import configclass

CollisionOptimizeMode = Literal["coacd", "single_hull", "obb"]
LinkAuditAction = Literal["kept", "stripped", "coacd", "single_hull", "obb"]


@configclass
class URDFCollisionOptimizeCfg:
    """Configuration for URDF collision decomposition and optimization.

    Attributes:
        mode: Collision generation strategy. ``"coacd"`` runs multi-hull CoACD
            decomposition (requires ``open3d`` and ``dexsim``); ``"single_hull"``
            fits one compact watertight convex hull per link (``<= max_hull_vertices``,
            requires ``scipy``); ``"obb"`` emits analytical URDF ``<box>`` primitives
            in pure NumPy.
        output_dir: Optional directory for the generated URDF and meshes. When
            set, the source URDF directory is left untouched and unmodified visual
            or kept collision meshes are staged via short relative symlinks under
            ``vis/`` (avoiding native URDF loader path-length limits). When
            ``None``, outputs are written beside the source URDF under
            ``Collision/`` to preserve legacy behavior.
        max_convex_hull_num: Maximum CoACD hulls per mesh when ``mode="coacd"``.
        max_hull_vertices: Maximum vertices per hull when ``mode="single_hull"``.
        hull_tolerance_m: Maximum outside-violation stopping tolerance in metres
            when ``mode="single_hull"``.
        include_links: Optional regex patterns selecting which links to process.
            When ``None``, all links are eligible.
        exclude_links: Regex patterns for links whose original collisions are kept.
        strip_collision_links: Regex patterns for selected links whose
            ``<collision>`` elements are removed (for example micro-tip frames or
            overlapping casings) while preserving ``<visual>`` and kinematic frames.
        min_link_mass_kg: Optional lower bound (kg) for clamping near-zero masses
            on selected links, with a consistent solid-sphere diagonal inertia
            floor for solver numerical conditioning.
        recompute_inertia: Recompute link mass, COM, and inertia from generated
            collision geometry at unit density.
        scale: Optional per-axis scale factors ``(x, y, z)``.
        strip_gazebo_and_transmission: Remove top-level ``<gazebo>`` and
            ``<transmission>`` XML tags from the output URDF.
        audit_json_name: Optional filename (written inside the output directory)
            for persisting :class:`URDFCollisionAuditReport` as JSON.
    """

    mode: CollisionOptimizeMode = "coacd"
    output_dir: str | None = None
    max_convex_hull_num: int = 16
    max_hull_vertices: int = 64
    hull_tolerance_m: float = 1.5e-4
    include_links: tuple[str, ...] | list[str] | None = None
    exclude_links: tuple[str, ...] | list[str] = ()
    strip_collision_links: tuple[str, ...] | list[str] = ()
    min_link_mass_kg: float | None = None
    recompute_inertia: bool = False
    scale: tuple[float, float, float] | list[float] | None = None
    strip_gazebo_and_transmission: bool = False
    audit_json_name: str | None = None

    def __post_init__(self) -> None:
        """Validate configuration parameters on initialization."""
        if self.mode not in ("coacd", "single_hull", "obb"):
            raise ValueError(
                f"Unsupported mode {self.mode!r}; expected 'coacd', 'single_hull', or 'obb'."
            )
        if self.max_convex_hull_num < 1:
            raise ValueError(
                f"max_convex_hull_num must be >= 1, got {self.max_convex_hull_num}"
            )
        if self.max_hull_vertices < 4:
            raise ValueError(
                f"max_hull_vertices must be >= 4, got {self.max_hull_vertices}"
            )
        if self.hull_tolerance_m < 0.0:
            raise ValueError(
                f"hull_tolerance_m must be >= 0.0, got {self.hull_tolerance_m}"
            )
        if self.min_link_mass_kg is not None and self.min_link_mass_kg < 0.0:
            raise ValueError(
                f"min_link_mass_kg must be >= 0.0, got {self.min_link_mass_kg}"
            )
        if self.scale is not None:
            if len(self.scale) != 3 or any(float(v) <= 0.0 for v in self.scale):
                raise ValueError(
                    f"scale must contain 3 positive floats, got {self.scale!r}"
                )


@dataclass(frozen=True)
class LinkCollisionAudit:
    """Per-link before/after collision geometry audit record."""

    link_name: str
    action: LinkAuditAction
    original_faces: int = 0
    optimized_faces: int = 0
    optimized_vertices: int = 0
    hull_count: int = 0
    watertight: bool = True
    convex: bool = True
    max_outside_error_mm: float = 0.0
    original_mass_kg: float | None = None
    optimized_mass_kg: float | None = None
    collision_asset: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the per-link audit record to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class URDFCollisionAuditReport:
    """Structured geometry and mass audit report for a processed URDF."""

    source_urdf: str
    source_urdf_sha256: str
    output_urdf: str
    output_urdf_sha256: str
    mode: CollisionOptimizeMode
    processed_link_count: int
    active_collision_link_count: int
    stripped_collision_links: tuple[str, ...]
    clamped_mass_links: tuple[str, ...]
    total_faces_before: int
    total_faces_after: int
    face_reduction_ratio: float
    max_outside_error_mm: float
    all_active_watertight: bool
    preserved_joint_count: int
    preserved_mimic_count: int
    links: tuple[LinkCollisionAudit, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audit report to a JSON-compatible dictionary."""
        return {
            "source_urdf": self.source_urdf,
            "source_urdf_sha256": self.source_urdf_sha256,
            "output_urdf": self.output_urdf,
            "output_urdf_sha256": self.output_urdf_sha256,
            "mode": self.mode,
            "processed_link_count": self.processed_link_count,
            "active_collision_link_count": self.active_collision_link_count,
            "stripped_collision_links": list(self.stripped_collision_links),
            "clamped_mass_links": list(self.clamped_mass_links),
            "total_faces_before": self.total_faces_before,
            "total_faces_after": self.total_faces_after,
            "face_reduction_ratio": self.face_reduction_ratio,
            "max_outside_error_mm": self.max_outside_error_mm,
            "all_active_watertight": self.all_active_watertight,
            "preserved_joint_count": self.preserved_joint_count,
            "preserved_mimic_count": self.preserved_mimic_count,
            "links": [item.to_dict() for item in self.links],
        }


def _matches_any(name: str, patterns: Sequence[str] | None) -> bool:
    if not patterns:
        return False
    return any(re.search(pat, name) is not None for pat in patterns)


def generate_urdf_collision_convexes(
    urdf_path: str,
    output_urdf_name: str,
    max_convex_hull_num: int = 16,
    recompute_inertia: bool = False,
    scale: np.ndarray | Sequence[float] | None = None,
    *,
    mode: CollisionOptimizeMode = "coacd",
    output_dir: str | None = None,
    max_hull_vertices: int = 64,
    hull_tolerance_m: float = 1.5e-4,
    include_links: Sequence[str] | None = None,
    exclude_links: Sequence[str] = (),
    strip_collision_links: Sequence[str] = (),
    min_link_mass_kg: float | None = None,
    strip_gazebo_and_transmission: bool = False,
    audit_json_name: str | None = None,
    cfg: URDFCollisionOptimizeCfg | None = None,
) -> URDFCollisionAuditReport:
    """Generate optimized collision meshes and a rewritten URDF copy.

    Preserves full backward compatibility with the original CoACD call signature
    while supporting isolated ``output_dir`` staging, lightweight ``single_hull``
    and ``obb`` modes, per-link regex filtering/stripping, micro-mass clamping,
    and structured geometry auditing.

    Args:
        urdf_path: Path to the source URDF.
        output_urdf_name: Filename of the generated URDF.
        max_convex_hull_num: Maximum CoACD hulls per mesh (``mode="coacd"``).
        recompute_inertia: Recompute inertial properties from collision geometry.
        scale: Optional 3-element per-axis scale factors ``[x, y, z]``.
        mode: Collision mode (``"coacd"``, ``"single_hull"``, or ``"obb"``).
        output_dir: Optional output directory; leaves source directory unmodified.
        max_hull_vertices: Maximum vertices per hull (``mode="single_hull"``).
        hull_tolerance_m: Hull stopping tolerance in metres (``mode="single_hull"``).
        include_links: Optional link-name regex whitelist.
        exclude_links: Link-name regex blacklist whose collisions stay untouched.
        strip_collision_links: Link-name regex list whose ``<collision>`` tags are removed.
        min_link_mass_kg: Optional minimum link mass clamp (kg) for processed links.
        strip_gazebo_and_transmission: Remove ``<gazebo>`` and ``<transmission>`` tags.
        audit_json_name: Optional JSON filename for saving the audit report.
        cfg: Optional :class:`URDFCollisionOptimizeCfg`; overrides individual kwargs.

    Returns:
        :class:`URDFCollisionAuditReport` summarizing geometry and mass changes.
    """
    if cfg is not None:
        resolved_cfg = cfg
    else:
        scale_tuple = tuple(float(v) for v in scale) if scale is not None else None
        resolved_cfg = URDFCollisionOptimizeCfg(
            mode=mode,
            output_dir=output_dir,
            max_convex_hull_num=max_convex_hull_num,
            max_hull_vertices=max_hull_vertices,
            hull_tolerance_m=hull_tolerance_m,
            include_links=tuple(include_links) if include_links is not None else None,
            exclude_links=tuple(exclude_links),
            strip_collision_links=tuple(strip_collision_links),
            min_link_mass_kg=min_link_mass_kg,
            recompute_inertia=recompute_inertia,
            scale=scale_tuple,
            strip_gazebo_and_transmission=strip_gazebo_and_transmission,
            audit_json_name=audit_json_name,
        )

    decomposer = URDFModifider(urdf_path, cfg=resolved_cfg)
    decomposer.decompose_collisions()
    return decomposer.save_urdf(output_urdf_name)


class URDFModifider:
    """URDF collision mesh decomposer and optimizer.

    Supports both legacy kwargs (``max_convex_hull_num``, ``recompute_inertia``,
    ``scale``) and structured :class:`URDFCollisionOptimizeCfg`.
    """

    def __init__(
        self,
        urdf_path: str,
        cfg: URDFCollisionOptimizeCfg | None = None,
        **kwargs: Any,
    ) -> None:
        self.urdf_path = str(Path(urdf_path).resolve())
        if not os.path.isfile(self.urdf_path):
            raise FileNotFoundError(f"Source URDF not found: {self.urdf_path}")
        self.urdf_dir = os.path.dirname(self.urdf_path)
        self.urdf = ET.parse(self.urdf_path)
        self.root = self.urdf.getroot()

        if cfg is not None:
            self.cfg = cfg
        else:
            raw_scale = kwargs.get("scale", None)
            scale_val = (
                tuple(float(v) for v in raw_scale) if raw_scale is not None else None
            )
            self.cfg = URDFCollisionOptimizeCfg(
                mode=kwargs.get("mode", "coacd"),
                output_dir=kwargs.get("output_dir", None),
                max_convex_hull_num=kwargs.get("max_convex_hull_num", 16),
                max_hull_vertices=kwargs.get("max_hull_vertices", 64),
                hull_tolerance_m=kwargs.get("hull_tolerance_m", 1.5e-4),
                include_links=kwargs.get("include_links", None),
                exclude_links=tuple(kwargs.get("exclude_links", ())),
                strip_collision_links=tuple(kwargs.get("strip_collision_links", ())),
                min_link_mass_kg=kwargs.get("min_link_mass_kg", None),
                recompute_inertia=kwargs.get("recompute_inertia", False),
                scale=scale_val,
                strip_gazebo_and_transmission=kwargs.get(
                    "strip_gazebo_and_transmission", False
                ),
                audit_json_name=kwargs.get("audit_json_name", None),
            )
        self.cfg.validate()

        # Legacy attribute compatibility
        self.max_convex_hull_num = self.cfg.max_convex_hull_num
        self.recompute_inertia = self.cfg.recompute_inertia
        self.scale = self.cfg.scale

        self.output_dir = (
            str(Path(self.cfg.output_dir).resolve())
            if self.cfg.output_dir is not None
            else self.urdf_dir
        )
        self._isolated_output = self.cfg.output_dir is not None
        self._staged_refs: dict[Path, str] = {}
        self._link_audits: list[LinkCollisionAudit] = []
        self._stripped_links: list[str] = []
        self._clamped_mass_links: list[str] = []
        self._processed_link_count = 0
        self._active_collision_link_count = 0
        self._total_faces_before = 0
        self._total_faces_after = 0
        self._max_outside_error_mm = 0.0
        self.audit_report: URDFCollisionAuditReport | None = None

    def _stage_rel_mesh(self, resolved_path: Path) -> str:
        """Stage a short relative symlink under ``output_dir/vis/``."""
        if resolved_path not in self._staged_refs:
            vis_dir = Path(self.output_dir) / "vis"
            vis_dir.mkdir(parents=True, exist_ok=True)
            rel_name = f"vis/m{len(self._staged_refs)}{resolved_path.suffix}"
            link_path = Path(self.output_dir) / rel_name
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            link_path.symlink_to(resolved_path)
            self._staged_refs[resolved_path] = rel_name
        return self._staged_refs[resolved_path]

    def _resolve_mesh_path(self, filename: str) -> Path | None:
        if not filename or filename.startswith("package://"):
            return None
        cand_out = (Path(self.output_dir) / filename).resolve()
        if cand_out.is_file():
            return cand_out
        cand_src = (Path(self.urdf_dir) / filename).resolve()
        if cand_src.is_file():
            return cand_src
        return None

    def _is_link_selected(self, link_name: str) -> bool:
        if _matches_any(link_name, self.cfg.exclude_links):
            return False
        if self.cfg.include_links is None:
            return True
        return _matches_any(link_name, self.cfg.include_links)

    def _clamp_micro_mass(
        self,
        link_name: str,
        link: ET.Element,
    ) -> tuple[float | None, float | None]:
        inertial = link.find("inertial")
        orig_mass: float | None = None
        opt_mass: float | None = None
        if inertial is not None:
            mass_el = inertial.find("mass")
            if mass_el is not None and mass_el.get("value") is not None:
                orig_mass = float(mass_el.get("value", "0"))
                opt_mass = orig_mass

        if (
            inertial is not None
            and orig_mass is not None
            and self.cfg.min_link_mass_kg is not None
            and self.cfg.min_link_mass_kg > 0.0
            and orig_mass < self.cfg.min_link_mass_kg
        ):
            opt_mass = float(self.cfg.min_link_mass_kg)
            mass_el = inertial.find("mass")
            if mass_el is not None:
                mass_el.set("value", f"{opt_mass:.8g}")
            inertia_el = inertial.find("inertia")
            if inertia_el is not None:
                min_i = max(1e-8, 0.4 * opt_mass * (0.002**2))
                for attr in ("ixx", "iyy", "izz"):
                    cur = float(inertia_el.get(attr, "0"))
                    if cur < min_i:
                        inertia_el.set(attr, f"{min_i:.8g}")
            self._clamped_mass_links.append(link_name)
        return orig_mass, opt_mass

    def decompose_collisions(self) -> None:
        """Run collision decomposition/optimization across eligible URDF links."""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        self._link_audits.clear()
        self._stripped_links.clear()
        self._clamped_mass_links.clear()
        self._processed_link_count = 0
        self._active_collision_link_count = 0
        self._total_faces_before = 0
        self._total_faces_after = 0
        self._max_outside_error_mm = 0.0

        if self.cfg.strip_gazebo_and_transmission:
            for tag in ("gazebo", "transmission"):
                for elem in list(self.root.findall(tag)):
                    self.root.remove(elem)

        if self.scale is not None:
            self.scale_urdf(list(self.scale))

        if self._isolated_output:
            for mesh_elem in self.root.findall(".//visual//mesh"):
                raw_fn = mesh_elem.get("filename", "")
                resolved = self._resolve_mesh_path(raw_fn)
                if resolved is not None and not str(resolved).startswith(
                    self.output_dir + os.sep
                ):
                    mesh_elem.set("filename", self._stage_rel_mesh(resolved))

        for link in self.root.findall("link"):
            link_name = link.get("name", "")
            self.decomposite_link_collision(link_name, link)
            if self.recompute_inertia:
                self.recompute_link_inertia(link)

    def _keep_link(self, link_name: str, link: ET.Element) -> None:
        inertial = link.find("inertial")
        mass_val: float | None = None
        if inertial is not None:
            mass_el = inertial.find("mass")
            if mass_el is not None and mass_el.get("value") is not None:
                mass_val = float(mass_el.get("value", "0"))
        if self._isolated_output:
            for mesh_elem in link.findall("./collision//mesh"):
                raw_fn = mesh_elem.get("filename", "")
                resolved = self._resolve_mesh_path(raw_fn)
                if resolved is not None and not str(resolved).startswith(
                    self.output_dir + os.sep
                ):
                    mesh_elem.set("filename", self._stage_rel_mesh(resolved))
        self._link_audits.append(
            LinkCollisionAudit(
                link_name=link_name,
                action="kept",
                original_mass_kg=mass_val,
                optimized_mass_kg=mass_val,
            )
        )

    def _collect_link_mesh_vertices(
        self,
        elements: list[ET.Element],
    ) -> tuple[int, list[np.ndarray]]:
        total_faces = 0
        verts_list: list[np.ndarray] = []
        for elem in elements:
            mesh_el = elem.find("./geometry/mesh")
            if mesh_el is None:
                continue
            mesh_path = self._resolve_mesh_path(mesh_el.get("filename", ""))
            if mesh_path is None:
                continue
            tris = read_mesh_triangles(mesh_path)
            total_faces += len(tris)
            verts = tris.reshape(-1, 3)

            scale_txt = mesh_el.get("scale")
            if scale_txt:
                sx, sy, sz = parse_vec3(scale_txt)
                verts = verts * np.array([sx, sy, sz], dtype=np.float64)

            origin_el = elem.find("origin")
            if origin_el is not None:
                xyz = np.array(parse_vec3(origin_el.get("xyz")), dtype=np.float64)
                rpy = parse_vec3(origin_el.get("rpy"))
                rot = rpy_to_rotation_matrix(rpy)
                verts = verts @ rot.T + xyz

            verts_list.append(verts)
        return total_faces, verts_list

    def decomposite_link_collision(
        self,
        link_name: str,
        link: ET.Element,
    ) -> None:
        """Process collision geometry for a single URDF link."""
        if not self._is_link_selected(link_name):
            self._keep_link(link_name, link)
            return

        self._processed_link_count += 1
        orig_mass, opt_mass = self._clamp_micro_mass(link_name, link)

        collisions = list(link.findall("collision"))
        visuals = list(link.findall("visual"))

        # Strip degenerate or redundant colliders if requested
        if _matches_any(link_name, self.cfg.strip_collision_links):
            orig_faces, _ = self._collect_link_mesh_vertices(collisions)
            self._total_faces_before += orig_faces
            for col in collisions:
                link.remove(col)
            self._stripped_links.append(link_name)
            self._link_audits.append(
                LinkCollisionAudit(
                    link_name=link_name,
                    action="stripped",
                    original_faces=orig_faces,
                    optimized_faces=0,
                    optimized_vertices=0,
                    hull_count=0,
                    watertight=True,
                    convex=True,
                    max_outside_error_mm=0.0,
                    original_mass_kg=orig_mass,
                    optimized_mass_kg=opt_mass,
                )
            )
            return

        if self.cfg.mode in ("single_hull", "obb"):
            source_elems = collisions if collisions else visuals
            if not source_elems:
                self._link_audits.append(
                    LinkCollisionAudit(
                        link_name=link_name,
                        action="kept",
                        original_mass_kg=orig_mass,
                        optimized_mass_kg=opt_mass,
                    )
                )
                return

            orig_faces, verts_list = self._collect_link_mesh_vertices(source_elems)
            if not verts_list:
                # Primitive collisions or links without mesh files stay unchanged
                self._link_audits.append(
                    LinkCollisionAudit(
                        link_name=link_name,
                        action="kept",
                        original_mass_kg=orig_mass,
                        optimized_mass_kg=opt_mass,
                    )
                )
                return

            self._total_faces_before += orig_faces
            all_verts = np.vstack(verts_list)
            for col in collisions:
                link.remove(col)

            self._active_collision_link_count += 1
            new_col = ET.SubElement(link, "collision")

            if self.cfg.mode == "single_hull":
                col_subdir = "col" if self._isolated_output else "Collision"
                col_dir = Path(self.output_dir) / col_subdir
                col_dir.mkdir(parents=True, exist_ok=True)
                hull_verts, hull_faces, err_mm, wt = build_watertight_convex_hull(
                    all_verts,
                    max_vertices=self.cfg.max_hull_vertices,
                    tol_m=self.cfg.hull_tolerance_m,
                )
                safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", link_name) or "link"
                out_stl = col_dir / f"{safe_stem}.stl"
                write_binary_stl(out_stl, hull_verts, hull_faces)
                rel_col = f"{col_subdir}/{safe_stem}.stl"
                ET.SubElement(new_col, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
                geom_el = ET.SubElement(new_col, "geometry")
                ET.SubElement(geom_el, "mesh", {"filename": rel_col})
                self._total_faces_after += len(hull_faces)
                self._max_outside_error_mm = max(self._max_outside_error_mm, err_mm)
                self._link_audits.append(
                    LinkCollisionAudit(
                        link_name=link_name,
                        action="single_hull",
                        original_faces=orig_faces,
                        optimized_faces=len(hull_faces),
                        optimized_vertices=len(hull_verts),
                        hull_count=1,
                        watertight=wt,
                        convex=True,
                        max_outside_error_mm=round(err_mm, 4),
                        original_mass_kg=orig_mass,
                        optimized_mass_kg=opt_mass,
                        collision_asset=str(out_stl),
                    )
                )
            else:
                center, rpy, extents = fit_oriented_box(all_verts)
                ET.SubElement(
                    new_col,
                    "origin",
                    {"xyz": format_vec3(center), "rpy": format_vec3(rpy)},
                )
                geom_el = ET.SubElement(new_col, "geometry")
                ET.SubElement(geom_el, "box", {"size": format_vec3(extents)})
                self._total_faces_after += 12
                self._link_audits.append(
                    LinkCollisionAudit(
                        link_name=link_name,
                        action="obb",
                        original_faces=orig_faces,
                        optimized_faces=12,
                        optimized_vertices=8,
                        hull_count=1,
                        watertight=True,
                        convex=True,
                        max_outside_error_mm=0.0,
                        original_mass_kg=orig_mass,
                        optimized_mass_kg=opt_mass,
                    )
                )
            return

        # Default mode="coacd" (preserves legacy CoACD workflow with lazy heavy imports)
        visual = link.find("visual")
        collision = link.find("collision")
        if visual is None and collision is None:
            logger.log_warning(
                f"Link {link_name} has no visual and collision geometry."
            )
            self._link_audits.append(
                LinkCollisionAudit(
                    link_name=link_name,
                    action="kept",
                    original_mass_kg=orig_mass,
                    optimized_mass_kg=opt_mass,
                )
            )
            return
        geom = (
            visual.find("geometry")
            if collision is None and visual is not None
            else collision.find("geometry") if collision is not None else None
        )
        if geom is None:
            logger.log_warning(f"Link {link_name} has no geometry.")
            self._link_audits.append(
                LinkCollisionAudit(
                    link_name=link_name,
                    action="kept",
                    original_mass_kg=orig_mass,
                    optimized_mass_kg=opt_mass,
                )
            )
            return
        mesh_elem = geom.find("mesh")
        if mesh_elem is None:
            logger.log_warning(f"Link {link_name} geometry is not a mesh.")
            self._link_audits.append(
                LinkCollisionAudit(
                    link_name=link_name,
                    action="kept",
                    original_mass_kg=orig_mass,
                    optimized_mass_kg=opt_mass,
                )
            )
            return
        mesh_filename = mesh_elem.get("filename", "")
        mesh_path_obj = self._resolve_mesh_path(mesh_filename)
        if mesh_path_obj is None:
            logger.log_warning(
                f"Mesh file {os.path.join(self.urdf_dir, mesh_filename)} does not exist."
            )
            self._link_audits.append(
                LinkCollisionAudit(
                    link_name=link_name,
                    action="kept",
                    original_mass_kg=orig_mass,
                    optimized_mass_kg=opt_mass,
                )
            )
            return

        mesh_path = str(mesh_path_obj)
        mesh_base_name = os.path.basename(mesh_filename).split(".")[0]

        import open3d as o3d
        from dexsim.kit.meshproc.convex_decomposition import (
            convex_decomposition_coacd,
        )
        from dexsim.kit.meshproc.utility import mesh_list_to_file

        mesh = o3d.t.io.read_triangle_mesh(mesh_path)
        orig_faces = (
            int(len(mesh.triangle["indices"]))
            if hasattr(mesh, "triangle") and "indices" in mesh.triangle
            else 0
        )
        _, convex_meshes = convex_decomposition_coacd(
            mesh, max_convex_hull_num=self.max_convex_hull_num
        )
        convex_mesh_file = f"{mesh_base_name}_auto_convex.obj"
        col_subdir = "col" if self._isolated_output else "Collision"
        collision_dir = os.path.join(self.output_dir, col_subdir)
        os.makedirs(collision_dir, exist_ok=True)
        collision_relative_path = f"{col_subdir}/{convex_mesh_file}"
        out_mesh_path = os.path.join(self.output_dir, collision_relative_path)

        mesh_list_to_file(
            save_path=out_mesh_path,
            mesh_list=convex_meshes,
        )

        if collision is None:
            collision = ET.SubElement(link, "collision")
            collision_origin = ET.SubElement(collision, "origin")
            visual_origin = visual.find("origin") if visual is not None else None
            if visual_origin is not None:
                collision_origin.set("xyz", visual_origin.get("xyz", "0 0 0"))
                collision_origin.set("rpy", visual_origin.get("rpy", "0 0 0"))
            else:
                collision_origin.set("xyz", "0 0 0")
                collision_origin.set("rpy", "0 0 0")
            geom = ET.SubElement(collision, "geometry")
            mesh_tag = ET.SubElement(geom, "mesh")
            mesh_tag.set("filename", collision_relative_path)
        else:
            geom = collision.find("geometry")
            mesh_tag = geom.find("mesh") if geom is not None else None
            if mesh_tag is not None:
                mesh_tag.set("filename", collision_relative_path)

        opt_faces = sum(
            int(len(m.triangle["indices"]))
            for m in convex_meshes
            if hasattr(m, "triangle") and "indices" in m.triangle
        )
        opt_verts = sum(
            int(len(m.vertex["positions"]))
            for m in convex_meshes
            if hasattr(m, "vertex") and "positions" in m.vertex
        )
        self._active_collision_link_count += 1
        self._total_faces_before += orig_faces
        self._total_faces_after += opt_faces
        self._link_audits.append(
            LinkCollisionAudit(
                link_name=link_name,
                action="coacd",
                original_faces=orig_faces,
                optimized_faces=opt_faces,
                optimized_vertices=opt_verts,
                hull_count=len(convex_meshes),
                watertight=True,
                convex=True,
                max_outside_error_mm=0.0,
                original_mass_kg=orig_mass,
                optimized_mass_kg=opt_mass,
                collision_asset=out_mesh_path,
            )
        )

    def recompute_link_inertia(self, link: ET.Element) -> None:
        """Recompute mass, COM, and inertia tensor from the link collision mesh."""
        collision = link.find("collision")
        if collision is None or not self.has_mesh(collision):
            return
        geom = collision.find("geometry")
        mesh_elem = geom.find("mesh") if geom is not None else None
        if mesh_elem is None:
            return
        mesh_path = self._resolve_mesh_path(mesh_elem.get("filename", ""))
        if mesh_path is None:
            return
        mass, com, inertia = self.compute_inertia_from_mesh(str(mesh_path))
        if mass is None or com is None or inertia is None:
            return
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
        inertia_elem.set("ixx", str(inertia[0]))
        inertia_elem.set("iyy", str(inertia[1]))
        inertia_elem.set("izz", str(inertia[2]))
        inertia_elem.set("ixy", str(inertia[3]))
        inertia_elem.set("ixz", str(inertia[4]))
        inertia_elem.set("iyz", str(inertia[5]))

    @staticmethod
    def compute_inertia_from_mesh(
        mesh_path: str,
        density: float = 1.0,
    ) -> tuple[float | None, np.ndarray | None, list[float] | None]:
        """Compute mass, center of mass, and inertia tensor from a mesh file."""
        import trimesh

        mesh = trimesh.load(mesh_path, force="mesh")
        if isinstance(mesh, trimesh.Scene):
            if len(mesh.geometry) == 0:
                logger.log_warning(f"Mesh scene {mesh_path} has no geometry.")
                return None, None, None
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

        if not mesh.is_watertight:
            logger.log_warning(
                f"Mesh {mesh_path} is not watertight. Inertia computation may be inaccurate."
            )
        mesh.density = density

        mass = float(mesh.mass)
        center_of_mass = np.asarray(mesh.center_mass, dtype=np.float64)
        inertia_mat = mesh.moment_inertia
        inertia = [
            float(inertia_mat[0, 0]),
            float(inertia_mat[1, 1]),
            float(inertia_mat[2, 2]),
            float(inertia_mat[0, 1]),
            float(inertia_mat[0, 2]),
            float(inertia_mat[1, 2]),
        ]
        return mass, center_of_mass, inertia

    def has_mesh(self, colli_visual: ET.Element | None) -> bool:
        """Return True when ``colli_visual`` references an existing mesh file."""
        if colli_visual is None:
            return False
        geom = colli_visual.find("geometry")
        if geom is None:
            return False
        mesh = geom.find("mesh")
        if mesh is None:
            return False
        filename = mesh.get("filename", "")
        return self._resolve_mesh_path(filename) is not None

    def scale_urdf(self, scale: Sequence[float]) -> None:
        """Scale URDF inertial, visual, collision meshes, origins, and prismatic limits.

        Args:
            scale: Per-axis scale factors ``[scale_x, scale_y, scale_z]``.
        """
        import trimesh

        scale_dir = os.path.join(self.output_dir, "Scale")
        os.makedirs(scale_dir, exist_ok=True)

        for link in self.root.findall("link"):
            inertial_elem = link.find("inertial")
            if inertial_elem is not None:
                origin_elem = inertial_elem.find("origin")
                if origin_elem is not None:
                    xyz = origin_elem.get("xyz", "0 0 0").split()
                    xyz = [str(float(x) * float(s)) for x, s in zip(xyz, scale)]
                    origin_elem.set("xyz", " ".join(xyz))
                mass_elem = inertial_elem.find("mass")
                if mass_elem is not None:
                    mass = float(mass_elem.get("value", "1.0"))
                    mass_elem.set(
                        "value",
                        str(mass * float(scale[0]) * float(scale[1]) * float(scale[2])),
                    )

            visual_elem = link.find("visual")
            if visual_elem is not None:
                origin_elem = visual_elem.find("origin")
                if origin_elem is not None:
                    xyz = origin_elem.get("xyz", "0 0 0").split()
                    xyz = [str(float(x) * float(s)) for x, s in zip(xyz, scale)]
                    origin_elem.set("xyz", " ".join(xyz))
                geometry_elem = visual_elem.find("geometry")
                if geometry_elem is not None:
                    mesh_elem = geometry_elem.find("mesh")
                    if mesh_elem is not None:
                        mesh_filename = mesh_elem.get("filename", "")
                        mesh_base_name = os.path.basename(mesh_filename).split(".")[0]
                        mesh_path = self._resolve_mesh_path(mesh_filename)
                        if mesh_path is not None:
                            mesh = trimesh.load(str(mesh_path), process=False)
                            mesh.apply_scale(scale)
                            visual_scale_dir = os.path.join(
                                scale_dir, f"visual_{mesh_base_name}"
                            )
                            os.makedirs(visual_scale_dir, exist_ok=True)
                            scale_relative_path = os.path.join(
                                "Scale", f"visual_{mesh_base_name}", "scaled.obj"
                            )
                            mesh.export(
                                os.path.join(self.output_dir, scale_relative_path)
                            )
                            mesh_elem.set("filename", scale_relative_path)

            collision_elem = link.find("collision")
            if collision_elem is not None:
                origin_elem = collision_elem.find("origin")
                if origin_elem is not None:
                    xyz = origin_elem.get("xyz", "0 0 0").split()
                    xyz = [str(float(x) * float(s)) for x, s in zip(xyz, scale)]
                    origin_elem.set("xyz", " ".join(xyz))
                geometry_elem = collision_elem.find("geometry")
                if geometry_elem is not None:
                    mesh_elem = geometry_elem.find("mesh")
                    if mesh_elem is not None:
                        mesh_filename = mesh_elem.get("filename", "")
                        mesh_base_name = os.path.basename(mesh_filename).split(".")[0]
                        mesh_path = self._resolve_mesh_path(mesh_filename)
                        if mesh_path is not None:
                            mesh = trimesh.load(str(mesh_path), process=False)
                            mesh.apply_scale(scale)
                            collision_scale_dir = os.path.join(
                                scale_dir, f"colli_{mesh_base_name}"
                            )
                            os.makedirs(collision_scale_dir, exist_ok=True)
                            scale_relative_path = os.path.join(
                                "Scale",
                                f"colli_{mesh_base_name}",
                                f"scaled_{mesh_base_name}.obj",
                            )
                            mesh.export(
                                os.path.join(self.output_dir, scale_relative_path)
                            )
                            mesh_elem.set("filename", scale_relative_path)

        for joint in self.root.findall("joint"):
            origin_elem = joint.find("origin")
            if origin_elem is not None:
                xyz = origin_elem.get("xyz", "0 0 0").split()
                xyz = [str(float(x) * float(s)) for x, s in zip(xyz, scale)]
                origin_elem.set("xyz", " ".join(xyz))
            if joint.get("type") == "prismatic":
                limit_elem = joint.find("limit")
                if limit_elem is not None:
                    lower = float(limit_elem.get("lower", "0.0"))
                    upper = float(limit_elem.get("upper", "0.0"))
                    limit_elem.set("lower", str(lower * float(scale[0])))
                    limit_elem.set("upper", str(upper * float(scale[0])))

    def save_urdf(self, output_urdf_name: str) -> URDFCollisionAuditReport:
        """Write the processed URDF and return the structured audit report."""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        output_path = Path(self.output_dir) / output_urdf_name
        ET.indent(self.urdf, space="  ")
        self.urdf.write(str(output_path), encoding="utf-8", xml_declaration=True)

        movable_joints = [
            j for j in self.root.findall("joint") if j.get("type") != "fixed"
        ]
        mimic_joints = [j for j in movable_joints if j.find("mimic") is not None]
        active_audits = [
            a for a in self._link_audits if a.action in ("coacd", "single_hull", "obb")
        ]
        ratio = (
            round(self._total_faces_before / max(self._total_faces_after, 1), 2)
            if self._total_faces_before > 0
            else 1.0
        )

        report = URDFCollisionAuditReport(
            source_urdf=self.urdf_path,
            source_urdf_sha256=hashlib.sha256(
                Path(self.urdf_path).read_bytes()
            ).hexdigest(),
            output_urdf=str(output_path.resolve()),
            output_urdf_sha256=hashlib.sha256(output_path.read_bytes()).hexdigest(),
            mode=self.cfg.mode,
            processed_link_count=self._processed_link_count,
            active_collision_link_count=self._active_collision_link_count,
            stripped_collision_links=tuple(self._stripped_links),
            clamped_mass_links=tuple(self._clamped_mass_links),
            total_faces_before=self._total_faces_before,
            total_faces_after=self._total_faces_after,
            face_reduction_ratio=ratio,
            max_outside_error_mm=round(self._max_outside_error_mm, 4),
            all_active_watertight=all(a.watertight for a in active_audits),
            preserved_joint_count=len(movable_joints),
            preserved_mimic_count=len(mimic_joints),
            links=tuple(self._link_audits),
        )
        self.audit_report = report

        if self.cfg.audit_json_name:
            audit_path = Path(self.output_dir) / self.cfg.audit_json_name
            audit_path.write_text(
                json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return report


if __name__ == "__main__":
    from embodichain.toolkits.acd.cli import main

    main()


__all__ = [
    "LinkCollisionAudit",
    "URDFCollisionAuditReport",
    "URDFCollisionOptimizeCfg",
    "URDFModifider",
    "generate_urdf_collision_convexes",
]
