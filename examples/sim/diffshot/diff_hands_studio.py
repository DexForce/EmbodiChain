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

"""Two-hand Unitree G1 Differentiable DexUni basketball studio showcase.

Compares **Unitree G1 + Native Rubber Hand** against **Unitree G1 + InspireHand**
(composed non-destructively in OpenUSD with full two-tone COLLADA visual meshes
and palm + 5-fingertip convex-hull contact meshes) on the same half-court shot
using EmbodiChain's Gym-free Differentiable DexUni (``pure_mujoco`` GPU analytic
adjoint) pipeline and renders both in the sunlit architectural **EmbodiChain
Performance Studio** at native ``1920x1080`` Offline RT quality (``spp=32``,
OptiX full-resolution offscreen denoising, 4-8 bounces, ACES filmic tone
mapping, and a live 240 Hz 12-loop DexUni ``CableObject`` deformable cotton net).

Usage::

    # Full two-hand optimization, hollow-rim validation, and 1080p RT showcase
    python -m examples.sim.diffshot.diff_hands_studio \\
      --hand both --stage all --spp 32 \\
      --output outputs/diffshot_hands_studio

    # Fast look-dev keyframe inspection before full-length rendering
    python -m examples.sim.diffshot.diff_hands_studio \\
      --hand both --stage lookdev --spp 16 \\
      --output outputs/diffshot_hands_studio
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.spatial.transform import Rotation
import torch

from embodichain.compute.trajectory import (
    BSplineTrajectoryParam,
    BSplineTrajectorySpec,
)
from embodichain.data import get_data_path
from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    DenoisingCfg,
    JointDrivePropertiesCfg,
    LightCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    RobotCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.diff import (
    BatchedOptGuardCfg,
    DifferentiableDynamicsSession,
    DifferentiableRollout,
    DifferentiableTrajOptCfg,
    DifferentiableTrajectoryOptimizer,
    TrajOptProblem,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.sensors import CameraCfg, ContactSensorCfg
from embodichain.lab.sim.shapes import CubeCfg, CylinderCfg, PlaneCfg, SphereCfg

from .arena_assets import (
    _build_torus_mesh,
    _load_font,
    add_deformable_cable_net,
    build_basketball_material,
    ensure_arena_textures,
)
from .diff_overhead_16spot import (
    DiffShotSpot,
    NUM_KNOTS,
    PELVIS_HEIGHT_M,
    UPPER_DOF_COUNT,
    UPPER_START_IDX,
    _ball_contact_attrs,
    _build_stable_warmstart_knots,
    _compute_stable_overhead_loss,
    _robot_contact_attrs,
    _shared_mujoco_options,
    _shooting_drive_maps_stable,
    _stable_upper_bounds,
    build_stable_shot_pocket_qpos,
)
from .director_demo import (
    DirectorCamera,
    _capture_rgb,
    _cross_dissolve,
    _interp_ball_pose,
    _interp_qpos,
    _pose7_to_tensor,
)
from .scene import (
    DiffShotSceneCfg,
    build_backboard_cfg,
    build_hoop_rim_cfg,
    resolve_unitree_g1_source,
)
from .scoring import (
    HoopGeometryCfg,
    SHOT_TYPE_NONE,
    SHOT_TYPE_SWISH,
    ShotScoreTracker,
    compute_min_rim_clearance_m,
)

__all__ = [
    "DEFAULT_HERO_SPOT",
    "INSPIRE_CONTACT_LINK_SUFFIXES",
    "INSPIRE_LEFT_GUIDE_QPOS",
    "INSPIRE_RIGHT_SHOOT_QPOS",
    "add_performance_studio_lighting",
    "add_performance_studio_visuals",
    "build_hands_comparison_sheet",
    "build_max_quality_studio_rt_cfg",
    "compose_g1_inspire_shooting_usd",
    "optimize_and_validate_hand_variant",
    "render_hand_studio_demo",
]

DEFAULT_HERO_SPOT = DiffShotSpot("R-Elbow (2.25m, -18 deg)", 2.25, -18.0, 0.0, 49.5)

INSPIRE_CONTACT_LINK_SUFFIXES: frozenset[str] = frozenset(
    {
        "hand_base_link",
        "thumb_distal",
        "index_distal",
        "middle_distal",
        "ring_distal",
        "pinky_distal",
    }
)

INSPIRE_RIGHT_SHOOT_QPOS: dict[str, float] = {
    "R_thumb_MCP_joint1": 0.90,
    "R_thumb_MCP_joint2": 1.48,
    "R_thumb_PIP_joint": 0.14,
    "R_thumb_DIP_joint": 0.12,
    "R_index_MCP_joint": 0.28,
    "R_index_DIP_joint": 0.26,
    "R_middle_MCP_joint": 0.25,
    "R_middle_DIP_joint": 0.24,
    "R_ring_MCP_joint": 0.28,
    "R_ring_DIP_joint": 0.26,
    "R_pinky_MCP_joint": 0.32,
    "R_pinky_DIP_joint": 0.28,
}

INSPIRE_LEFT_GUIDE_QPOS: dict[str, float] = {
    "L_thumb_MCP_joint1": 0.86,
    "L_thumb_MCP_joint2": 1.46,
    "L_thumb_PIP_joint": 0.12,
    "L_thumb_DIP_joint": 0.10,
    "L_index_MCP_joint": 0.22,
    "L_index_DIP_joint": 0.20,
    "L_middle_MCP_joint": 0.20,
    "L_middle_DIP_joint": 0.18,
    "L_ring_MCP_joint": 0.22,
    "L_ring_DIP_joint": 0.20,
    "L_pinky_MCP_joint": 0.25,
    "L_pinky_DIP_joint": 0.22,
}

_USD_BAKER_VERSION = "1"


# ----------------------------------------------------------------------------
# Self-contained OpenUSD frozen-hand URDF->USD baker & G1+InspireHand composer
# ----------------------------------------------------------------------------


def _parse_floats(
    text: str | None, count: int, default: tuple[float, ...]
) -> np.ndarray:
    if not text:
        return np.asarray(default, dtype=np.float64)
    vals = [float(x) for x in text.strip().split()]
    if len(vals) != count:
        return np.asarray(default, dtype=np.float64)
    return np.asarray(vals, dtype=np.float64)


def _urdf_origin_to_matrix(origin_elem: ET.Element | None) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    if origin_elem is None:
        return mat
    xyz = _parse_floats(origin_elem.get("xyz"), 3, (0.0, 0.0, 0.0))
    rpy = _parse_floats(origin_elem.get("rpy"), 3, (0.0, 0.0, 0.0))
    mat[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    mat[:3, 3] = xyz
    return mat


def _rot_matrix_to_quat_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    q_xyzw = Rotation.from_matrix(rot).as_quat()
    return float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])


def _set_usd_xform_pose(
    xformable: Any, pose: np.ndarray, *, scale: np.ndarray | None = None
) -> None:
    from pxr import Gf, UsdGeom

    w, x, y, z = _rot_matrix_to_quat_wxyz(pose[:3, :3])
    t = pose[:3, 3]
    xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Vec3d(float(t[0]), float(t[1]), float(t[2]))
    )
    xformable.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    if scale is not None and not np.allclose(scale, 1.0):
        xformable.AddScaleOp().Set(
            Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2]))
        )


def _extract_mesh_parts(
    mesh_path: Path, *, is_visual: bool
) -> list[
    tuple[Any, tuple[float, float, float, float] | None, float | None, float | None]
]:
    import trimesh

    loaded = trimesh.load(str(mesh_path), process=False)
    if isinstance(loaded, trimesh.Scene):
        sub_meshes = list(loaded.dump(concatenate=False))
        if not is_visual:
            merged = trimesh.util.concatenate(sub_meshes) if sub_meshes else None
            return [(merged, None, None, None)] if merged is not None else []
        parts = []
        for sub in sub_meshes:
            if (
                not isinstance(sub, trimesh.Trimesh)
                or len(sub.vertices) == 0
                or len(sub.faces) == 0
            ):
                continue
            parts.append((sub, *_extract_trimesh_pbr(sub)))
        return parts
    if (
        isinstance(loaded, trimesh.Trimesh)
        and len(loaded.vertices) > 0
        and len(loaded.faces) > 0
    ):
        if is_visual:
            return [(loaded, *_extract_trimesh_pbr(loaded))]
        return [(loaded, None, None, None)]
    return []


def _extract_trimesh_pbr(
    mesh: Any,
) -> tuple[tuple[float, float, float, float] | None, float | None, float | None]:
    visual = getattr(mesh, "visual", None)
    material = getattr(visual, "material", None) if visual is not None else None
    if material is None:
        return None, None, None
    rgba: tuple[float, float, float, float] | None = None
    raw_color = getattr(material, "baseColorFactor", None)
    if raw_color is None:
        raw_color = getattr(material, "main_color", None)
    if raw_color is None:
        raw_color = getattr(material, "diffuse", None)
    if raw_color is not None:
        arr = np.asarray(raw_color, dtype=np.float64).ravel()
        if arr.size >= 3:
            if np.max(arr[:3]) > 1.0:
                arr = arr / 255.0
            alpha = float(arr[3]) if arr.size >= 4 else 1.0
            rgba = (
                float(np.clip(arr[0], 0.0, 1.0)),
                float(np.clip(arr[1], 0.0, 1.0)),
                float(np.clip(arr[2], 0.0, 1.0)),
                float(np.clip(alpha, 0.0, 1.0)),
            )
    metallic = getattr(material, "metallicFactor", None)
    roughness = getattr(material, "roughnessFactor", None)
    m_out = (
        float(np.clip(float(metallic), 0.0, 1.0))
        if metallic is not None and np.isfinite(float(metallic))
        else None
    )
    r_out = (
        float(np.clip(float(roughness), 0.0, 1.0))
        if roughness is not None and np.isfinite(float(roughness))
        else None
    )
    return rgba, m_out, r_out


def _compute_urdf_hand_cache_sig(
    urdf_path: Path,
    joint_positions: Mapping[str, float],
    contact_link_suffixes: frozenset[str],
    *,
    robot_el: ET.Element | None = None,
) -> str:
    """Compute a content-addressed cache key covering URDF XML, pose, and all referenced meshes."""
    sig_hash = hashlib.sha256()
    sig_hash.update(_USD_BAKER_VERSION.encode("utf-8"))
    sig_hash.update(urdf_path.read_bytes())
    sig_hash.update(
        json.dumps(
            {
                "qpos": sorted(
                    (k, round(float(v), 6)) for k, v in joint_positions.items()
                ),
                "coll": sorted(contact_link_suffixes),
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    if robot_el is None:
        robot_el = ET.parse(urdf_path).getroot()
    urdf_dir = urdf_path.parent
    mesh_refs: dict[str, Path] = {}
    for link_el in robot_el.findall("link"):
        for tag in ("visual", "collision"):
            for elem in link_el.findall(tag):
                geom_el = elem.find("geometry")
                mesh_el = geom_el.find("mesh") if geom_el is not None else None
                if mesh_el is None or not mesh_el.get("filename"):
                    continue
                raw_fn = mesh_el.attrib["filename"]
                mesh_refs[raw_fn] = (urdf_dir / raw_fn).resolve()
    for raw_fn in sorted(mesh_refs):
        m_path = mesh_refs[raw_fn]
        sig_hash.update(raw_fn.encode("utf-8"))
        sig_hash.update(b"\x00")
        if m_path.is_file():
            sig_hash.update(m_path.read_bytes())
        else:
            sig_hash.update(b"<missing>")
        sig_hash.update(b"\x00")
    return sig_hash.hexdigest()[:16]


def _bake_frozen_urdf_hand_usd(
    urdf_path: Path,
    out_usda: Path,
    *,
    joint_positions: Mapping[str, float],
    contact_link_suffixes: frozenset[str],
) -> Path:
    """Bake a URDF hand into a wrist-child USD Xform with full visuals and core convex colliders."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    tree = ET.parse(urdf_path)
    robot_el = tree.getroot()
    urdf_dir = urdf_path.parent

    sig = _compute_urdf_hand_cache_sig(
        urdf_path,
        joint_positions,
        contact_link_suffixes,
        robot_el=robot_el,
    )
    sig_path = out_usda.with_suffix(out_usda.suffix + ".sig")
    if out_usda.exists() and sig_path.exists() and sig_path.read_text().strip() == sig:
        return out_usda

    links: dict[str, ET.Element] = {
        el.attrib["name"]: el for el in robot_el.findall("link")
    }
    children_of: dict[str, list[ET.Element]] = {name: [] for name in links}
    has_parent: set[str] = set()
    for j_el in robot_el.findall("joint"):
        p_name = j_el.find("parent").attrib["link"]  # type: ignore[union-attr]
        c_name = j_el.find("child").attrib["link"]  # type: ignore[union-attr]
        children_of[p_name].append(j_el)
        has_parent.add(c_name)

    roots = [name for name in links if name not in has_parent]
    if len(roots) != 1:
        raise ValueError(f"Expected 1 root link in {urdf_path}, found {roots}.")
    root_link = roots[0]

    # Forward kinematics in the hand's root-link frame for the frozen shooting pose
    world_pose: dict[str, np.ndarray] = {root_link: np.eye(4, dtype=np.float64)}
    order: list[str] = []
    q_bfs: deque[str] = deque([root_link])
    while q_bfs:
        cur = q_bfs.popleft()
        order.append(cur)
        for j_el in children_of[cur]:
            c_name = j_el.find("child").attrib["link"]  # type: ignore[union-attr]
            j_name = j_el.attrib["name"]
            j_type = j_el.attrib.get("type", "fixed").lower()
            t_orig = _urdf_origin_to_matrix(j_el.find("origin"))
            t_motion = np.eye(4, dtype=np.float64)
            q_val = float(joint_positions.get(j_name, 0.0))
            if j_type in ("revolute", "continuous") and abs(q_val) > 1e-12:
                ax_el = j_el.find("axis")
                axis = _parse_floats(
                    ax_el.get("xyz") if ax_el is not None else None, 3, (1.0, 0.0, 0.0)
                )
                axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
                t_motion[:3, :3] = Rotation.from_rotvec(axis * q_val).as_matrix()
            elif j_type == "prismatic" and abs(q_val) > 1e-12:
                ax_el = j_el.find("axis")
                axis = _parse_floats(
                    ax_el.get("xyz") if ax_el is not None else None, 3, (1.0, 0.0, 0.0)
                )
                axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
                t_motion[:3, 3] = axis * q_val
            world_pose[c_name] = world_pose[cur] @ t_orig @ t_motion
            q_bfs.append(c_name)

    out_usda.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_usda.with_name(f".{out_usda.stem}.tmp{out_usda.suffix}")
    if tmp_path.exists():
        tmp_path.unlink()

    stage = Usd.Stage.CreateNew(str(tmp_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)

    root_prim = UsdGeom.Xform.Define(stage, Sdf.Path(f"/{urdf_path.stem}"))
    stage.SetDefaultPrim(root_prim.GetPrim())
    mats_root = UsdGeom.Scope.Define(
        stage, root_prim.GetPath().AppendChild("Materials")
    ).GetPath()
    mat_cache: dict[tuple[float, ...], Any] = {}

    def _get_mat(
        rgba: tuple[float, float, float, float],
        metallic: float | None,
        roughness: float | None,
    ) -> Any:
        m = 0.05 if metallic is None else metallic
        r = 0.45 if roughness is None else roughness
        key = (
            round(rgba[0], 4),
            round(rgba[1], 4),
            round(rgba[2], 4),
            round(rgba[3], 4),
            round(m, 3),
            round(r, 3),
        )
        if key in mat_cache:
            return mat_cache[key]
        m_path = mats_root.AppendChild(f"mat_{len(mat_cache)}")
        mat = UsdShade.Material.Define(stage, m_path)
        sh = UsdShade.Shader.Define(stage, m_path.AppendChild("PreviewSurface"))
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(float(rgba[0]), float(rgba[1]), float(rgba[2]))
        )
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(m))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(r))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        mat_cache[key] = mat
        return mat

    for lname in order:
        l_el = links[lname]
        l_xform = UsdGeom.Xform.Define(stage, root_prim.GetPath().AppendChild(lname))
        _set_usd_xform_pose(l_xform, world_pose[lname])

        # Author all visual meshes (full multi-material two-tone COLLADA detail)
        for v_idx, v_el in enumerate(l_el.findall("visual")):
            geom_el = v_el.find("geometry")
            mesh_el = geom_el.find("mesh") if geom_el is not None else None
            if mesh_el is None or not mesh_el.get("filename"):
                continue
            m_path = (urdf_dir / mesh_el.attrib["filename"]).resolve()
            scale = _parse_floats(mesh_el.get("scale"), 3, (1.0, 1.0, 1.0))
            orig = _urdf_origin_to_matrix(v_el.find("origin"))
            parts = _extract_mesh_parts(m_path, is_visual=True)
            for p_idx, (mesh_obj, rgba, metallic, roughness) in enumerate(parts):
                verts = np.asarray(mesh_obj.vertices, dtype=np.float32)
                faces = np.asarray(mesh_obj.faces, dtype=np.int32)
                if faces.ndim == 2 and faces.shape[1] == 3 and faces.shape[0] > 0:
                    distinct = (
                        (faces[:, 0] != faces[:, 1])
                        & (faces[:, 1] != faces[:, 2])
                        & (faces[:, 0] != faces[:, 2])
                    )
                    area2 = np.linalg.norm(
                        np.cross(
                            verts[faces[:, 1]] - verts[faces[:, 0]],
                            verts[faces[:, 2]] - verts[faces[:, 0]],
                        ),
                        axis=1,
                    )
                    faces = faces[distinct & np.isfinite(area2) & (area2 > 1e-12)]
                if faces.shape[0] == 0:
                    continue
                pname = (
                    f"visual_{v_idx}" if len(parts) == 1 else f"visual_{v_idx}_p{p_idx}"
                )
                u_mesh = UsdGeom.Mesh.Define(
                    stage, l_xform.GetPath().AppendChild(pname)
                )
                u_mesh.CreatePointsAttr([Gf.Vec3f(*v.tolist()) for v in verts])
                u_mesh.CreateFaceVertexCountsAttr([3] * int(faces.shape[0]))
                u_mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
                u_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                try:
                    vn = np.asarray(mesh_obj.vertex_normals, dtype=np.float32)
                    if vn.shape == verts.shape and np.all(np.isfinite(vn)):
                        u_mesh.CreateNormalsAttr([Gf.Vec3f(*n.tolist()) for n in vn])
                        u_mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                except Exception:
                    pass
                _set_usd_xform_pose(u_mesh, orig, scale=scale)
                col = rgba if rgba is not None else (0.85, 0.85, 0.85, 1.0)
                u_mesh.CreateDisplayColorAttr([Gf.Vec3f(*col[:3])])
                u_mesh.CreateDisplayOpacityAttr([float(col[3])])
                UsdShade.MaterialBindingAPI.Apply(u_mesh.GetPrim()).Bind(
                    _get_mat(col, metallic, roughness)
                )

        # Author real convex-hull contact meshes on palm + 5 fingertips
        if not any(lname.endswith(suf) for suf in contact_link_suffixes):
            continue
        for c_idx, c_el in enumerate(l_el.findall("collision")):
            geom_el = c_el.find("geometry")
            mesh_el = geom_el.find("mesh") if geom_el is not None else None
            if mesh_el is None or not mesh_el.get("filename"):
                continue
            m_path = (urdf_dir / mesh_el.attrib["filename"]).resolve()
            scale = _parse_floats(mesh_el.get("scale"), 3, (1.0, 1.0, 1.0))
            orig = _urdf_origin_to_matrix(c_el.find("origin"))
            parts = _extract_mesh_parts(m_path, is_visual=False)
            for p_idx, (mesh_obj, _, _, _) in enumerate(parts):
                verts = np.asarray(mesh_obj.vertices, dtype=np.float32)
                faces = np.asarray(mesh_obj.faces, dtype=np.int32)
                if faces.ndim == 2 and faces.shape[1] == 3 and faces.shape[0] > 0:
                    distinct = (
                        (faces[:, 0] != faces[:, 1])
                        & (faces[:, 1] != faces[:, 2])
                        & (faces[:, 0] != faces[:, 2])
                    )
                    area2 = np.linalg.norm(
                        np.cross(
                            verts[faces[:, 1]] - verts[faces[:, 0]],
                            verts[faces[:, 2]] - verts[faces[:, 0]],
                        ),
                        axis=1,
                    )
                    faces = faces[distinct & np.isfinite(area2) & (area2 > 1e-12)]
                if faces.shape[0] == 0:
                    continue
                pname = (
                    f"collision_{c_idx}"
                    if len(parts) == 1
                    else f"collision_{c_idx}_p{p_idx}"
                )
                u_mesh = UsdGeom.Mesh.Define(
                    stage, l_xform.GetPath().AppendChild(pname)
                )
                u_mesh.CreatePointsAttr([Gf.Vec3f(*v.tolist()) for v in verts])
                u_mesh.CreateFaceVertexCountsAttr([3] * int(faces.shape[0]))
                u_mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
                u_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                _set_usd_xform_pose(u_mesh, orig, scale=scale)
                u_mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
                UsdPhysics.CollisionAPI.Apply(
                    u_mesh.GetPrim()
                ).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(
                    u_mesh.GetPrim()
                ).CreateApproximationAttr("convexHull")

    stage.GetRootLayer().Save()
    tmp_path.replace(out_usda)
    sig_path.write_text(sig, encoding="utf-8")
    return out_usda


def compose_g1_inspire_shooting_usd(cache_dir: Path | None = None) -> Path:
    """Compose ``UnitreeG1Locomotion/g1.usda`` with dual InspireHands in OpenUSD.

    Deactivates Unitree G1's native rubber hand meshes and hand capsules via
    ``active = false``, bakes both ``InspireLeftHand`` and ``InspireRightHand``
    into natural basketball shooting/guiding finger postures as wrist-child
    Xforms (matching ``g1.usda``'s wrist-child convention), preserves all 26
    two-tone COLLADA visual meshes, and attaches 6 real ``.stl`` ``CONVEX_MESH``
    contact meshes per hand (palm + 5 fingertips) so ``shape_collision_filter_pairs``
    stays at 903 (< 1024) and DexUni runs in 100% ``pure_mujoco`` GPU analytic
    adjoint + CUDA Graph mode.

    Args:
        cache_dir: Optional directory for cached component and composed ``.usda``
            files. Defaults to ``~/.cache/embodichain/diffshot_hands_usd``.

    Returns:
        Resolved path to the composed ``g1_inspire_shoot_pure_mujoco.usda`` file.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    out_dir = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else (Path.home() / ".cache" / "embodichain" / "diffshot_hands_usd")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    g1_usd = Path(get_data_path("UnitreeG1Locomotion/g1.usda")).resolve()
    lh_urdf = Path(
        get_data_path("InspireHand/InspireLeftHand/InspireLeftHand.urdf")
    ).resolve()
    rh_urdf = Path(
        get_data_path("InspireHand/InspireRightHand/InspireRightHand.urdf")
    ).resolve()

    lh_usda = _bake_frozen_urdf_hand_usd(
        lh_urdf,
        out_dir / "InspireLeftHand_baked.usda",
        joint_positions=INSPIRE_LEFT_GUIDE_QPOS,
        contact_link_suffixes=INSPIRE_CONTACT_LINK_SUFFIXES,
    )
    rh_usda = _bake_frozen_urdf_hand_usd(
        rh_urdf,
        out_dir / "InspireRightHand_baked.usda",
        joint_positions=INSPIRE_RIGHT_SHOOT_QPOS,
        contact_link_suffixes=INSPIRE_CONTACT_LINK_SUFFIXES,
    )

    # Calibrated wrist-to-hand transforms (InspireLeftHand's root fake link adds Rx(pi))
    t_ins_l_base = np.eye(4, dtype=np.float64)
    t_ins_l_base[:3, :3] = np.array(
        [[0, 0, -1], [0, -1, 0], [-1, 0, 0]], dtype=np.float64
    )
    t_ins_l_base[:3, 3] = [0.0415, 0.0, 0.0]
    t_rx_pi = np.eye(4, dtype=np.float64)
    t_rx_pi[:3, :3] = Rotation.from_euler("x", math.pi).as_matrix()
    t_ins_l = t_ins_l_base @ t_rx_pi.T

    t_ins_r = np.eye(4, dtype=np.float64)
    t_ins_r[:3, :3] = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
    t_ins_r[:3, 3] = [0.0415, 0.0, 0.0]

    # Locate wrist link paths dynamically in UnitreeG1Locomotion/g1.usda
    base_stage = Usd.Stage.Open(str(g1_usd))
    default_prim = base_stage.GetDefaultPrim()
    root_name = default_prim.GetName() if default_prim else "g1_29dof_rev_1_0"
    wrist_paths: dict[str, Sdf.Path] = {}
    for prim in base_stage.Traverse():
        if prim.GetName() in (
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
        ) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            wrist_paths[prim.GetName()] = prim.GetPath()
    if len(wrist_paths) != 2:
        raise RuntimeError(f"Could not locate G1 wrist links in {g1_usd}.")

    composed_path = out_dir / "g1_inspire_shoot_pure_mujoco.usda"
    tmp_path = composed_path.with_name(f".{composed_path.stem}.tmp.usda")
    if tmp_path.exists():
        tmp_path.unlink()

    stage = Usd.Stage.CreateNew(str(tmp_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)

    root_xf = UsdGeom.Xform.Define(stage, Sdf.Path(f"/{root_name}"))
    root_xf.GetPrim().GetReferences().AddReference(str(g1_usd))
    stage.SetDefaultPrim(root_xf.GetPrim())

    attachments = (
        (
            "left_hand",
            wrist_paths["left_wrist_yaw_link"],
            lh_usda,
            t_ins_l,
            ("left_rubber_hand", "left_hand_collision"),
        ),
        (
            "right_hand",
            wrist_paths["right_wrist_yaw_link"],
            rh_usda,
            t_ins_r,
            ("right_rubber_hand", "right_hand_collision"),
        ),
    )
    for child_name, w_path, hand_usda, t_mount, disable_names in attachments:
        for dname in disable_names:
            over_prim = stage.OverridePrim(w_path.AppendChild(dname))
            over_prim.SetActive(False)
        hand_xf = UsdGeom.Xform.Define(stage, w_path.AppendChild(child_name))
        hand_xf.GetPrim().GetReferences().AddReference(str(hand_usda))
        _set_usd_xform_pose(hand_xf, t_mount)

    stage.GetRootLayer().Save()
    tmp_path.replace(composed_path)
    return composed_path


# ----------------------------------------------------------------------------
# Differentiable DexUni GPU Adjoint Optimization + 16-Segment Hollow-Rim Replay
# ----------------------------------------------------------------------------


def optimize_and_validate_hand_variant(
    *,
    hand_tag: str,
    g1_asset_path: str,
    output_dir: Path,
    enable_multiccd: bool,
    use_forward_cuda_graph: bool = True,
    spot: DiffShotSpot = DEFAULT_HERO_SPOT,
    ball_offset: tuple[float, float, float] = (0.025, 0.032, 0.142),
    num_seeds: int = 4,
    num_iters: int = 115,
    horizon_steps: int = 22,
    lr: float = 0.025,
    total_replay_steps: int = 92,
) -> dict[str, Any]:
    """Optimize one G1 hand variant via DexUni GPU analytic adjoint and validate.

    Runs ``num_seeds`` parallel candidate trajectories on CUDA through
    :class:`~embodichain.lab.sim.diff.DifferentiableTrajectoryOptimizer`, then
    validates both Iter-0 and the converged controls in an independent
    non-differentiable 16-segment hollow-rim full-court DexUni replay, saving
    ``{hand_tag}_recordings.npz`` to ``output_dir``.

    Args:
        hand_tag: Identifier such as ``"native"`` or ``"inspire"``.
        g1_asset_path: Path to the Unitree G1 USD asset.
        output_dir: Output directory where ``{hand_tag}_recordings.npz`` is saved.
        enable_multiccd: Enable MuJoCo multi-CCD contact for convex-hull hand meshes.
        use_forward_cuda_graph: Capture forward rollouts in a CUDA graph.
        spot: Half-court shooting spot definition.
        ball_offset: Initial basketball offset relative to ``right_wrist_yaw_link``.
        num_seeds: Number of parallel candidate seeds optimized simultaneously.
        num_iters: Number of Adam + cosine-annealed gradient iterations.
        horizon_steps: Differentiable rollout horizon at 50 Hz (4 × 5 ms substeps).
        lr: Initial Adam learning rate for upper-body B-spline knots.
        total_replay_steps: Independent full-court replay length at 50 Hz.

    Returns:
        Summary dictionary with timing, Iter-0 miss, converged pure-swish
        metrics, minimum rim clearance, and optimizer-vs-replay parity errors.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    hoop = HoopGeometryCfg()
    spots = tuple(spot for _ in range(max(1, num_seeds)))
    num_envs = len(spots)

    _, profile = resolve_unitree_g1_source(explicit_path=g1_asset_path)
    desc = profile["robot"]
    joint_names = tuple(desc["joint_names"])
    q0_all = build_stable_shot_pocket_qpos(joint_names, profile)
    drives = _shooting_drive_maps_stable(joint_names, desc)

    mj_opts = _shared_mujoco_options()
    if enable_multiccd:
        mj_opts["njmax"] = 1024
        mj_opts["nconmax"] = 256
        mj_opts["enable_multiccd"] = True

    hoop_targets = [
        [
            s.distance_m,
            s.lateral_aim_offset_m,
            hoop.rim_center[2] - PELVIS_HEIGHT_M,
        ]
        for s in spots
    ]
    entry_angles_list = [s.entry_angle_deg for s in spots]

    sim_cfg = SimulationManagerCfg(
        headless=True,
        device="cuda:0",
        num_envs=num_envs,
        arena_space=6.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=0.02,
            num_substeps=4,
            requires_grad=True,
            sync_to_renderer=False,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "request_body_acceleration": False,
                "mujoco_options": mj_opts,
                "adjoint": {
                    "enabled": True,
                    "precision": "fp32",
                    "refinement_steps": 0,
                    "check_residual": False,
                    "use_forward_cuda_graph": use_forward_cuda_graph,
                    "deterministic": True,
                    "unsupported_pair_policy": "warn",
                },
            },
        ),
    )

    t0 = time.perf_counter()
    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="ccd_sync_box",
                body_type="static",
                init_pos=(0.0, 0.0, -10.0),
                shape=CubeCfg(size=[0.1, 0.1, 0.1]),
            )
        )
        sim.add_robot(
            RobotCfg(
                uid="robot",
                fpath=g1_asset_path,
                build_pk_chain=False,
                init_pos=(0.0, 0.0, PELVIS_HEIGHT_M),
                control_parts={"locomotion": list(joint_names)},
                asset_physics_mode="overlay",
                root_props=ArticulationRootPropertiesCfg(
                    fixed_base=True, self_collision_enabled=False
                ),
                joint_drive_props=JointDrivePropertiesCfg(
                    drive_type="force",
                    target_mode="position",
                    friction=0.0,
                    limit_stiffness=0.0,
                    limit_damping=0.0,
                    **drives,
                ),
                attrs=_robot_contact_attrs(),
            )
        )
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="basketball",
                body_type="dynamic",
                init_pos=(0.30, 0.0, 1.25),
                shape=SphereCfg(radius=hoop.ball_radius),
                attrs=_ball_contact_attrs(hoop),
            )
        )
        sim.prepare()
        session = DifferentiableDynamicsSession(
            sim,
            DifferentiationCfg(mode="dynamics", controlled_joints=joint_names),
            intervals=1,
        )
        view = session.dynamics_view
        device = view.device
        origins = view.world_origins(0)
        qidx_all = view.joint_qpos_indices(joint_names)
        qball, dball, _ = view.free_joint_addresses("basketball")
        j_low, j_high = view.joint_limits(joint_names)
        up_low, up_high = _stable_upper_bounds(j_low, j_high, device)

        q0_tensor = torch.tensor(q0_all, dtype=torch.float32, device=device)
        u0_q = (
            q0_tensor[UPPER_START_IDX:]
            .view(1, 1, UPPER_DOF_COUNT)
            .repeat(num_envs, 1, 1)
        )
        q_legs_seq = (
            q0_tensor[:UPPER_START_IDX]
            .view(1, 1, -1)
            .repeat(num_envs, horizon_steps, 1)
        )
        for stp in range(horizon_steps):
            ext = math.sin(min(1.0, stp / max(1, horizon_steps * 0.60)) * 0.5 * math.pi)
            q_legs_seq[:, stp, 0] = -0.22 + 0.12 * ext
            q_legs_seq[:, stp, 3] = 0.44 - 0.24 * ext
            q_legs_seq[:, stp, 4] = -0.22 + 0.12 * ext
            q_legs_seq[:, stp, 6] = -0.22 + 0.12 * ext
            q_legs_seq[:, stp, 9] = 0.44 - 0.24 * ext
            q_legs_seq[:, stp, 10] = -0.22 + 0.12 * ext

        mj_init = view.empty_mujoco_state(use_qpos0=True)
        mj_init[:, qidx_all] = q0_tensor.unsqueeze(0)
        st_probe = session.state_from_mujoco(mj_init)
        rh0, _ = view.body_poses(st_probe, "right_wrist_yaw_link", origin=origins)
        ball_init_pelvis = torch.cat(
            [
                rh0[:, 0:1] + ball_offset[0],
                rh0[:, 1:2] + ball_offset[1],
                rh0[:, 2:3] + ball_offset[2],
            ],
            dim=-1,
        )
        mj_init[:, qball : qball + 3] = ball_init_pelvis + origins
        mj_init[:, qball + 3 : qball + 7] = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]], device=device
        )
        initial_state = session.state_from_mujoco(mj_init)

        hoop_target_pelvis = torch.tensor(
            hoop_targets, dtype=torch.float32, device=device
        )
        entry_angles = torch.tensor(
            entry_angles_list, dtype=torch.float32, device=device
        )
        spline_param = BSplineTrajectoryParam(
            BSplineTrajectorySpec(
                num_steps=horizon_steps,
                num_knots=NUM_KNOTS,
                start_repeat=2,
                end_repeat=2,
                pin_start_indices=(0, 1, 2),
            ),
            device=device,
        )

        uk_ref = torch.clamp(
            _build_stable_warmstart_knots(q0_tensor, spots, NUM_KNOTS, device),
            up_low,
            up_high,
        ).detach()
        u_init = uk_ref.clone()
        gen = torch.Generator(device="cpu").manual_seed(7)
        for seed_i in range(1, num_envs):
            scale = 0.028 + 0.017 * (seed_i - 1)
            noise = (
                torch.randn(
                    u_init[seed_i : seed_i + 1].shape,
                    generator=gen,
                    dtype=torch.float32,
                ).to(device)
                * scale
            )
            noise[:, 0, :] = 0.0
            noise[:, :, :3] = 0.0
            u_init[seed_i : seed_i + 1] = torch.clamp(
                u_init[seed_i : seed_i + 1] + noise, up_low, up_high
            )

        init_tf = torch.tensor(
            [0.74 + 0.14 * ((s.distance_m - 2.05) / 1.10) for s in spots],
            dtype=torch.float32,
            device=device,
        )

        def _decode(
            u_knots: torch.Tensor,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            up_traj, uk_eff = spline_param.evaluate(
                u_knots, start_values=u0_q, low=up_low, high=up_high
            )
            return torch.cat([q_legs_seq, up_traj], dim=-1), (up_traj, uk_eff)

        def _evaluate(
            rollout: DifferentiableRollout,
            decoded_aux: tuple[torch.Tensor, torch.Tensor],
            aux_vars: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            up_traj, uk_eff = decoded_aux
            st_prev2, st_prev, st_last = rollout.states
            bp_last = view.qpos(st_last)[:, qball : qball + 3] - origins
            bv_prev2 = view.qvel(st_prev2)[:, dball : dball + 3]
            bv_prev = view.qvel(st_prev)[:, dball : dball + 3]
            bv_last = view.qvel(st_last)[:, dball : dball + 3]
            _, bw_last = view.body_velocities(st_last, "basketball")
            lh_last, _ = view.body_poses(st_last, "left_wrist_yaw_link", origin=origins)
            rh_last, _ = view.body_poses(
                st_last, "right_wrist_yaw_link", origin=origins
            )
            t_flight = torch.exp(aux_vars["log_tf"]).clamp(0.48, 1.42)
            loss_vec, metrics = _compute_stable_overhead_loss(
                bp_last,
                bv_last,
                bw_last,
                bv_prev,
                bv_prev2,
                lh_last,
                rh_last,
                hoop_target_pelvis,
                entry_angles,
                t_flight,
                up_traj,
                uk_eff,
                uk_ref,
                u0_q,
            )
            metrics["opt_pos"] = bp_last.detach()
            metrics["opt_vel"] = bv_last.detach()
            return loss_vec, metrics

        opt_cfg = DifferentiableTrajOptCfg(
            num_iters=num_iters,
            lr=lr,
            aux_lr_scale=0.55,
            lr_schedule="cosine",
            eta_min_scale=0.04,
            snapshot_iters=(0, num_iters - 1),
            tail_states=3,
            guard=BatchedOptGuardCfg(
                max_grad_norm=2.2,
                aux_grad_clip=1.5,
                rollback_on_invalid=True,
                rollback_after_iter=12,
                rollback_metric_key="rim_err",
                rollback_abs_threshold=2.2,
                rollback_delta_threshold=0.7,
            ),
        )
        problem = TrajOptProblem(
            initial_state=initial_state,
            initial_params=u_init,
            decode_controls=_decode,
            evaluate_rollout=_evaluate,
            param_low=up_low,
            param_high=up_high,
            aux_params={"log_tf": torch.log(init_tf)},
            aux_bounds={"log_tf": (math.log(0.48), math.log(1.42))},
            history_metric_keys=("rim_err",),
        )

        def _log_progress(
            it: int, metrics: dict[str, torch.Tensor], _best_loss: torch.Tensor
        ) -> None:
            step_log = 5 if num_iters <= 20 else 20
            if it % step_log == 0 or it == num_iters - 1:
                cur_cm = [
                    round(100.0 * float(x), 2)
                    for x in metrics["rim_err"].detach().cpu()
                ]
                print(
                    f"[{hand_tag} iter {it:3d}/{num_iters}] rim_err_cm={cur_cm} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        res = DifferentiableTrajectoryOptimizer(session, opt_cfg).optimize(
            problem, on_iter=_log_progress
        )
        elapsed_opt = time.perf_counter() - t0
        assert res.best_controls is not None and res.snapshot_controls is not None
        valid_mask_np = res.valid_mask.detach().cpu().numpy().astype(bool)
        best_controls = res.best_controls.detach().cpu().numpy().astype(np.float32)
        iter0_controls = np.asarray(res.snapshot_controls[0], dtype=np.float32).copy()
        iter0_finite = np.isfinite(iter0_controls).all(axis=(-2, -1))
        best_finite = np.isfinite(best_controls).all(axis=(-2, -1))
        valid_mask_np = valid_mask_np & best_finite
        if (
            (not bool(valid_mask_np.all()))
            or (not bool(best_finite.all()))
            or (not bool(iter0_finite.all()))
        ):
            with torch.no_grad():
                warm_ctrl, _ = _decode(u_init)
            warm_np = warm_ctrl.detach().cpu().numpy().astype(np.float32)
            bad_best = ~valid_mask_np
            if bool(bad_best.any()):
                best_controls[bad_best] = warm_np[bad_best]
            if not bool(iter0_finite.all()):
                iter0_controls[~iter0_finite] = warm_np[~iter0_finite]
        best_opt_vel = (
            res.best_metrics["opt_vel"].detach().cpu().numpy().astype(np.float32)
        )
        best_opt_pos = (
            res.best_metrics["opt_pos"].detach().cpu().numpy().astype(np.float32)
        )
        ball_init_np = ball_init_pelvis.detach().cpu().numpy().astype(np.float32)

    # Independent non-differentiable 16-segment hollow-rim full-court replay
    az = math.radians(spot.azimuth_deg)
    rx = hoop.rim_center[0] - spot.distance_m * math.cos(az)
    ry = hoop.rim_center[1] + spot.distance_m * math.sin(az)
    yaw_rad = math.atan2(hoop.rim_center[1] - ry, hoop.rim_center[0] - rx)
    yaw_deg = math.degrees(yaw_rad)
    c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
    rot_z = np.array(
        [[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    scene_cfg = DiffShotSceneCfg(hoop=hoop)
    sim_r_cfg = SimulationManagerCfg(
        headless=True,
        device="cuda:0",
        num_envs=num_envs,
        arena_space=16.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=0.02,
            num_substeps=4,
            use_cuda_graph=False,
            sync_to_renderer=False,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "request_body_acceleration": False,
                "mujoco_options": mj_opts,
            },
        ),
    )

    replays: dict[str, dict[str, Any]] = {}
    with SimulationManager(sim_r_cfg) as sim:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="court_floor",
                body_type="static",
                init_pos=(0.0, 0.0, 0.0),
                shape=PlaneCfg(size=[14.0, 14.0]),
            )
        )
        sim.add_rigid_object(build_backboard_cfg(scene_cfg))
        sim.add_rigid_object(build_hoop_rim_cfg(scene_cfg))
        robot = sim.add_robot(
            RobotCfg(
                uid="robot",
                fpath=g1_asset_path,
                build_pk_chain=False,
                init_pos=(rx, ry, PELVIS_HEIGHT_M),
                init_rot=(0.0, 0.0, yaw_deg),
                control_parts={"locomotion": list(joint_names)},
                asset_physics_mode="overlay",
                root_props=ArticulationRootPropertiesCfg(
                    fixed_base=True, self_collision_enabled=False
                ),
                joint_drive_props=JointDrivePropertiesCfg(
                    drive_type="force",
                    target_mode="position",
                    friction=0.0,
                    limit_stiffness=0.0,
                    limit_damping=0.0,
                    **drives,
                ),
                attrs=_robot_contact_attrs(),
            )
        )
        ball = sim.add_rigid_object(
            RigidObjectCfg(
                uid="basketball",
                body_type="dynamic",
                init_pos=(rx + 0.3, ry, 1.25),
                shape=SphereCfg(radius=hoop.ball_radius),
                attrs=_ball_contact_attrs(hoop),
            )
        )
        rim_cs = sim.add_sensor(
            ContactSensorCfg(
                uid="ball_rim_contact",
                rigid_uid_list=["basketball", "hoop_rim"],
                filter_need_both_actor=True,
                max_contacts_per_env=32,
            )
        )
        board_cs = sim.add_sensor(
            ContactSensorCfg(
                uid="ball_backboard_contact",
                rigid_uid_list=["basketball", "backboard"],
                filter_need_both_actor=True,
                max_contacts_per_env=32,
            )
        )
        sim.prepare()
        dev = torch.device(sim.device)
        robot_joint_names = tuple(robot.joint_names)
        j_map = torch.tensor(
            [joint_names.index(n) for n in robot_joint_names], device=dev
        )
        q0_robot = torch.as_tensor(q0_all, dtype=torch.float32, device=dev)[j_map]
        q0_t = q0_robot.unsqueeze(0).repeat(num_envs, 1)
        zero_v3 = torch.zeros((num_envs, 3), dtype=torch.float32, device=dev)

        root_poses = np.tile(
            np.array(
                [
                    rx,
                    ry,
                    PELVIS_HEIGHT_M,
                    0.0,
                    0.0,
                    math.sin(0.5 * yaw_rad),
                    math.cos(0.5 * yaw_rad),
                ],
                dtype=np.float32,
            ),
            (num_envs, 1),
        )
        root_t = torch.as_tensor(root_poses, dtype=torch.float32, device=dev)

        ball_poses0 = np.zeros((num_envs, 7), dtype=np.float32)
        for b in range(num_envs):
            bp_c = np.array([rx, ry, PELVIS_HEIGHT_M]) + rot_z @ ball_init_np[b]
            ball_poses0[b] = [bp_c[0], bp_c[1], bp_c[2], 0.0, 0.0, 0.0, 1.0]
        ball_pose0 = torch.as_tensor(ball_poses0, dtype=torch.float32, device=dev)
        env_ids = list(range(num_envs))

        tracker = ShotScoreTracker(num_envs=num_envs, hoop=hoop, device=dev)
        for phase_name, ctrl_np in (("iter0", iter0_controls), ("best", best_controls)):
            robot.set_state(
                env_ids=env_ids,
                root_pose=root_t,
                qpos=q0_t,
                target_qpos=q0_t,
                clear_dynamics=True,
            )
            ball.set_local_pose(ball_pose0)
            ball.set_velocity(zero_v3, zero_v3)
            tracker.reset()

            rec_q = np.zeros(
                (total_replay_steps + 1, num_envs, len(robot_joint_names)),
                dtype=np.float32,
            )
            rec_b = np.zeros((total_replay_steps + 1, num_envs, 7), dtype=np.float32)
            rec_bv = np.zeros((total_replay_steps + 1, num_envs, 3), dtype=np.float32)
            score_steps = np.full(num_envs, -1, dtype=np.int32)
            rec_q[0] = q0_t.detach().cpu().numpy()
            rec_b[0] = ball_poses0

            ctrl_t = torch.as_tensor(ctrl_np, dtype=torch.float32, device=dev)[
                ..., j_map
            ]
            for stp in range(total_replay_steps):
                idx = min(stp, horizon_steps - 1)
                robot.set_qpos(ctrl_t[:, idx, :], target=True)
                sim.update(step=1, render_final_step=False)
                b_pose = ball.get_local_pose()
                bp = b_pose[:, :3]
                bv = ball.body_data.lin_vel
                rec_q[stp + 1] = robot.get_qpos().detach().cpu().numpy()
                rec_b[stp + 1] = b_pose.detach().cpu().numpy()
                rec_bv[stp + 1] = bv.detach().cpu().numpy()
                rim_cs.update()
                board_cs.update()
                r_hit = rim_cs.get_data()["is_valid"].to(device=dev).any(dim=-1)
                b_hit = board_cs.get_data()["is_valid"].to(device=dev).any(dim=-1)
                prev_scored = tracker.scored.clone()
                tracker.update(bp, bv, rim_contact=r_hit, backboard_contact=b_hit)
                newly = tracker.scored & (~prev_scored)
                for idx_e in torch.nonzero(newly, as_tuple=False).flatten().tolist():
                    if score_steps[idx_e] < 0:
                        score_steps[idx_e] = stp + 1

            phase_valid = valid_mask_np if phase_name == "best" else iter0_finite
            scored_arr = tracker.scored.detach().cpu().numpy() & phase_valid
            shot_type_arr = np.where(
                phase_valid,
                tracker.shot_type.detach().cpu().numpy(),
                SHOT_TYPE_NONE,
            )
            score_steps[~phase_valid] = -1
            rad_arr = np.where(
                phase_valid,
                tracker.crossing_radial_error.detach().cpu().numpy(),
                np.nan,
            )
            ang_arr = np.where(
                phase_valid,
                tracker.entry_angle_deg.detach().cpu().numpy(),
                np.nan,
            )
            replays[phase_name] = {
                "qpos": rec_q,
                "ball": rec_b,
                "ball_vel": rec_bv,
                "scored": scored_arr,
                "shot_type": shot_type_arr,
                "score_step": score_steps,
                "radial_error_m": rad_arr,
                "entry_angle_deg": ang_arr,
            }

    best_b = 0
    best_rank = (99, 999.0)
    for b in range(num_envs):
        if not bool(valid_mask_np[b]):
            continue
        is_swish = int(replays["best"]["shot_type"][b]) == SHOT_TYPE_SWISH
        scored = bool(replays["best"]["scored"][b])
        dr = float(replays["best"]["radial_error_m"][b])
        rank = (
            0 if is_swish else (1 if scored else 2),
            dr if np.isfinite(dr) else 999.0,
        )
        if rank < best_rank:
            best_rank = rank
            best_b = b

    selected_valid = bool(valid_mask_np[best_b])
    rb_best = replays["best"]["ball"][:, best_b]
    rbv_best = replays["best"]["ball_vel"][:, best_b]
    min_clear_mm = float(compute_min_rim_clearance_m(rb_best[:, :3], hoop)) * 1000.0
    parity_v: float | None = None
    parity_p: float | None = None
    if (
        selected_valid
        and bool(np.isfinite(best_opt_vel[best_b]).all())
        and bool(np.isfinite(best_opt_pos[best_b]).all())
    ):
        exp_vel = rot_z @ best_opt_vel[best_b]
        parity_v = float(np.linalg.norm(rbv_best[horizon_steps] - exp_vel))
        exp_pos = np.array([rx, ry, PELVIS_HEIGHT_M]) + rot_z @ best_opt_pos[best_b]
        parity_p = float(np.linalg.norm(rb_best[horizon_steps, :3] - exp_pos))

    def _clean_metric(val: float, scale: float = 1.0) -> float | None:
        v = float(val) * scale
        return round(v, 2) if math.isfinite(v) else None

    info: dict[str, Any] = {
        "hand_tag": hand_tag,
        "g1_asset_path": g1_asset_path,
        "spot": {
            "label": spot.label,
            "distance_m": spot.distance_m,
            "azimuth_deg": spot.azimuth_deg,
            "robot_pos": [rx, ry, PELVIS_HEIGHT_M],
            "robot_yaw_deg": yaw_deg,
        },
        "opt_time_s": round(elapsed_opt, 2),
        "opt_iters": num_iters,
        "valid_mask": valid_mask_np.tolist(),
        "valid_count": int(valid_mask_np.sum()),
        "selected_seed": best_b,
        "selected_seed_valid": selected_valid,
        "iter0": {
            "scored": bool(replays["iter0"]["scored"][best_b]),
            "radial_error_cm": _clean_metric(
                replays["iter0"]["radial_error_m"][best_b], 100.0
            ),
        },
        "best": {
            "opt_valid": selected_valid,
            "scored": bool(replays["best"]["scored"][best_b]),
            "swish": int(replays["best"]["shot_type"][best_b]) == SHOT_TYPE_SWISH,
            "score_step": int(replays["best"]["score_step"][best_b]),
            "radial_error_cm": _clean_metric(
                replays["best"]["radial_error_m"][best_b], 100.0
            ),
            "entry_angle_deg": _clean_metric(
                replays["best"]["entry_angle_deg"][best_b], 1.0
            ),
            "min_rim_clearance_mm": round(min_clear_mm, 2),
            "parity_pos_m": parity_p,
            "parity_vel_mps": parity_v,
        },
    }
    print(f"[{hand_tag}] SUMMARY: {json.dumps(info, indent=2)}", flush=True)

    np.savez_compressed(
        output_dir / f"{hand_tag}_recordings.npz",
        robot_pos=np.array([rx, ry, PELVIS_HEIGHT_M], dtype=np.float32),
        robot_yaw_deg=np.array([yaw_deg], dtype=np.float32),
        qpos_iter0=replays["iter0"]["qpos"][:, best_b],
        ball_iter0=replays["iter0"]["ball"][:, best_b],
        qpos_best=replays["best"]["qpos"][:, best_b],
        ball_best=replays["best"]["ball"][:, best_b],
        ball_vel_best=replays["best"]["ball_vel"][:, best_b],
        score_step_best=np.array(
            [int(replays["best"]["score_step"][best_b])], dtype=np.int32
        ),
        horizon_steps=np.array([horizon_steps], dtype=np.int32),
    )
    return info


# ----------------------------------------------------------------------------
# Sunlit Architectural EmbodiChain Performance Studio + Max-Quality Offline RT
# ----------------------------------------------------------------------------


def build_max_quality_studio_rt_cfg(
    *, spp: int = 32, exposure: float = 0.96
) -> RenderCfg:
    """Build EmbodiChain's highest-fidelity native full-resolution Offline RT config.

    Disables DLSS resolution scaling in favor of 100% native-resolution OptiX
    offscreen denoising with 4-8 path-tracing bounces and ACES filmic tone mapping.

    Args:
        spp: Samples per pixel per frame (default ``32``).
        exposure: ACES filmic exposure multiplier.

    Returns:
        Configured :class:`~embodichain.lab.sim.cfg.RenderCfg`.
    """
    return RenderCfg(
        renderer="rt",
        spp=spp,
        denoising=DenoisingCfg(window="off", offscreen="optix"),
        tone_mapping_enabled=True,
        tone_mapping_type="aces",
        tone_mapping_exposure=exposure,
        min_bounces=4,
        max_bounces=8,
    )


def _ensure_studio_signage(cache_dir: Path) -> dict[str, str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    main_path = cache_dir / "studio_brand_plaque_v3.png"
    if not main_path.exists():
        w, h = 2048, 512
        img = Image.new("RGB", (w, h), (238, 236, 230))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, w, 14], fill=(42, 47, 55))
        draw.rectangle([0, h - 22, w, h], fill=(18, 162, 166))
        f_title = _load_font(154)
        f_sub = _load_font(48)
        title = "EmbodiChain"
        sub = "DIFFERENTIABLE  DEXUNI  PERFORMANCE  STUDIO"
        tw = draw.textbbox((0, 0), title, font=f_title)[2]
        sw = draw.textbbox((0, 0), sub, font=f_sub)[2]
        draw.text(((w - tw) // 2, 108), title, fill=(32, 38, 46), font=f_title)
        draw.text(((w - sw) // 2, 316), sub, fill=(18, 142, 148), font=f_sub)
        ImageOps.flip(img).save(main_path)
    return {"brand_plaque": str(main_path)}


def add_performance_studio_lighting(sim: SimulationManager) -> None:
    """Add firefly-free sunlit architectural daylight and overhead studio softboxes.

    Args:
        sim: Active :class:`~embodichain.lab.sim.SimulationManager` before
            ``prepare()``.
    """
    sim.add_light(
        LightCfg(
            uid="studio_sun_key",
            light_type="direction",
            direction=(-0.22, -0.58, -0.78),
            color=(1.0, 0.96, 0.90),
            intensity=2.15,
            enable_shadow=True,
        )
    )
    softboxes = [
        (
            "studio_softbox_paint",
            (-1.5, 0.0, 6.45),
            (0.0, 0.0, -1.0),
            4.6,
            2.2,
            30.0,
            (1.0, 0.97, 0.93),
        ),
        (
            "studio_softbox_mid",
            (-4.4, 0.0, 6.45),
            (0.05, 0.0, -1.0),
            4.8,
            2.2,
            26.0,
            (0.99, 0.97, 0.95),
        ),
        (
            "studio_softbox_wing_l",
            (-2.6, 3.2, 6.45),
            (0.08, -0.18, -1.0),
            4.0,
            2.0,
            24.0,
            (0.97, 0.98, 1.0),
        ),
        (
            "studio_softbox_wing_r",
            (-2.6, -3.2, 6.45),
            (0.08, 0.18, -1.0),
            4.0,
            2.0,
            24.0,
            (1.0, 0.97, 0.93),
        ),
    ]
    for uid, pos, direction, rw, rh, inten, col in softboxes:
        sim.add_light(
            LightCfg(
                uid=uid,
                light_type="rect",
                init_pos=pos,
                direction=direction,
                rect_width=rw,
                rect_height=rh,
                color=col,
                intensity=inten,
                enable_shadow=True,
            )
        )
    sim.add_light(
        LightCfg(
            uid="studio_sky_fill",
            light_type="direction",
            direction=(0.24, 0.42, -0.87),
            color=(0.88, 0.94, 1.0),
            intensity=1.05,
            enable_shadow=False,
        )
    )
    sim.add_light(
        LightCfg(
            uid="studio_warm_fill",
            light_type="direction",
            direction=(0.38, -0.22, -0.82),
            color=(1.0, 0.95, 0.89),
            intensity=0.52,
            enable_shadow=False,
        )
    )


def add_performance_studio_visuals(
    sim: SimulationManager,
    hoop: HoopGeometryCfg,
    *,
    textures: dict[str, dict[str, str]],
    cache_dir: Path,
    include_static_net: bool = True,
) -> None:
    """Construct the sunlit architectural EmbodiChain Performance Studio shell.

    Includes varnished maple hardwood court, coastal aqua-teal painted key,
    warm ivory plaster walls with slate wainscoting and teal trim, tall frosted
    daylight clerestory windows, full-height cedar acoustic slat hoop end-wall,
    sculpted hydraulic glass hoop system (``GlassClearSurface`` +
    ``SteelBrushed`` struts), courtside ball rack, and modern oak bench.

    Args:
        sim: Active :class:`~embodichain.lab.sim.SimulationManager` before
            ``prepare()``.
        hoop: Regulation hoop geometry configuration.
        textures: Procedural texture paths returned by
            :func:`~examples.sim.diffshot.arena_assets.ensure_arena_textures`.
        cache_dir: Directory for cached wall signage PNGs.
        include_static_net: Include a static woven cotton net (set ``False`` in
            live 240 Hz ``CableObject`` passes).
    """
    signage = _ensure_studio_signage(cache_dir)
    court_tex = textures["maple"]

    mat_maple = VisualMaterialCfg(
        uid="s_maple",
        base_color=[1.0, 0.97, 0.92, 1.0],
        base_color_texture=court_tex["albedo"],
        roughness=0.28,
        roughness_texture=court_tex["roughness"],
        normal_texture=court_tex["normal"],
        metallic=0.0,
    )
    mat_apron = VisualMaterialCfg(
        uid="s_apron", base_color=[0.80, 0.77, 0.72, 1.0], roughness=0.66, metallic=0.0
    )
    mat_key = VisualMaterialCfg(
        uid="s_key_aqua",
        base_color=[0.09, 0.60, 0.64, 1.0],
        roughness=0.32,
        metallic=0.02,
    )
    mat_line = VisualMaterialCfg(
        uid="s_line_white", base_color=[0.96, 0.97, 0.98, 1.0], roughness=0.35
    )
    mat_plaster = VisualMaterialCfg(
        uid="s_plaster", base_color=[0.89, 0.87, 0.83, 1.0], roughness=0.78
    )
    mat_pilaster = VisualMaterialCfg(
        uid="s_pilaster", base_color=[0.82, 0.80, 0.76, 1.0], roughness=0.68
    )
    mat_wainscot = VisualMaterialCfg(
        uid="s_wainscot", base_color=[0.30, 0.34, 0.38, 1.0], roughness=0.62
    )
    mat_teal_trim = VisualMaterialCfg(
        uid="s_teal_trim",
        base_color=[0.08, 0.68, 0.70, 1.0],
        roughness=0.36,
        metallic=0.10,
    )
    mat_cedar = VisualMaterialCfg(
        uid="s_cedar", base_color=[0.64, 0.43, 0.24, 1.0], roughness=0.52
    )
    mat_acoustic_felt = VisualMaterialCfg(
        uid="s_acoustic_felt", base_color=[0.18, 0.20, 0.24, 1.0], roughness=0.90
    )
    mat_frosted_window = VisualMaterialCfg(
        uid="s_frosted_window",
        base_color=[0.95, 0.98, 1.0, 1.0],
        emissive=[0.94, 0.97, 1.0],
        emissive_intensity=0.68,
        roughness=0.25,
    )
    mat_mullion = VisualMaterialCfg(
        uid="s_mullion",
        base_color=[0.20, 0.22, 0.26, 1.0],
        roughness=0.38,
        metallic=0.55,
    )
    mat_titanium = VisualMaterialCfg(
        uid="s_titanium",
        base_color=[0.26, 0.29, 0.34, 1.0],
        roughness=0.36,
        metallic=0.45,
    )
    mat_brushed_steel = VisualMaterialCfg.from_preset(
        "SteelBrushed", uid="s_brushed_steel"
    )
    mat_base_pad = VisualMaterialCfg(
        uid="s_base_pad",
        base_color=[0.11, 0.38, 0.42, 1.0],
        roughness=0.54,
        metallic=0.02,
    )
    mat_glass = VisualMaterialCfg.from_preset("GlassClearSurface", uid="s_glass")
    mat_rim = VisualMaterialCfg(
        uid="s_rim_orange",
        base_color=[0.95, 0.25, 0.05, 1.0],
        roughness=0.22,
        metallic=0.18,
    )
    mat_net_cotton = VisualMaterialCfg(
        uid="s_net_cotton", base_color=[0.95, 0.95, 0.94, 1.0], roughness=0.82
    )
    mat_ceiling = VisualMaterialCfg(
        uid="s_ceiling", base_color=[0.92, 0.91, 0.89, 1.0], roughness=0.85
    )
    mat_brand_plaque = VisualMaterialCfg(
        uid="s_brand_plaque",
        base_color=[1.0, 1.0, 1.0, 1.0],
        base_color_texture=signage["brand_plaque"],
        roughness=0.42,
    )
    mat_ball_prop = build_basketball_material(uid="s_rack_ball_mat", textures=textures)

    def _box(
        uid: str,
        pos: tuple[float, float, float],
        size: tuple[float, float, float],
        mat: VisualMaterialCfg,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        sim.add_visual_object(
            VisualObjectCfg(
                uid=uid,
                init_pos=pos,
                init_rot=rot,
                shape=CubeCfg(size=list(size), visual_material=mat),
            )
        )

    def _cyl(
        uid: str,
        pos: tuple[float, float, float],
        radius: float,
        length: float,
        mat: VisualMaterialCfg,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        sim.add_visual_object(
            VisualObjectCfg(
                uid=uid,
                init_pos=pos,
                init_rot=rot,
                shape=CylinderCfg(
                    radius=radius,
                    half_height=length * 0.5,
                    axis="Z",
                    visual_material=mat,
                ),
            )
        )

    # 1. Floor: limestone apron + inlaid maple court + aqua painted key + lines
    sim.add_visual_object(
        VisualObjectCfg(
            uid="studio_apron",
            init_pos=(-2.4, 0.0, -0.002),
            shape=PlaneCfg(size=[22.0, 18.0], visual_material=mat_apron),
        )
    )
    sim.add_visual_object(
        VisualObjectCfg(
            uid="studio_maple_court",
            init_pos=(-3.1, 0.0, 0.001),
            shape=PlaneCfg(size=[9.8, 10.6], visual_material=mat_maple),
        )
    )
    _box("studio_key", (-1.10, 0.0, 0.0025), (5.80, 3.60, 0.002), mat_key)
    lw = 0.052
    _box("line_baseline", (1.80, 0.0, 0.004), (lw, 10.60, 0.002), mat_line)
    _box("line_side_l", (-3.10, 5.30, 0.004), (9.80, lw, 0.002), mat_line)
    _box("line_side_r", (-3.10, -5.30, 0.004), (9.80, lw, 0.002), mat_line)
    _box("line_half", (-8.00, 0.0, 0.004), (lw, 10.60, 0.002), mat_line)
    _box("line_lane_l", (-1.10, 1.80, 0.004), (5.80, lw, 0.002), mat_line)
    _box("line_lane_r", (-1.10, -1.80, 0.004), (5.80, lw, 0.002), mat_line)
    _box("line_ft", (-4.00, 0.0, 0.004), (lw, 3.60, 0.002), mat_line)

    def _floor_arc(
        prefix: str, cx: float, cy: float, r: float, a0: float, a1: float, n: int
    ) -> None:
        angs = np.linspace(math.radians(a0), math.radians(a1), n + 1)
        for i in range(n):
            p0 = np.array([cx + r * math.cos(angs[i]), cy + r * math.sin(angs[i])])
            p1 = np.array(
                [cx + r * math.cos(angs[i + 1]), cy + r * math.sin(angs[i + 1])]
            )
            mid = 0.5 * (p0 + p1)
            seg_len = float(np.linalg.norm(p1 - p0)) + 0.008
            yaw = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
            _box(
                f"{prefix}_{i}",
                (float(mid[0]), float(mid[1]), 0.004),
                (seg_len, lw, 0.002),
                mat_line,
                rot=(0.0, 0.0, yaw),
            )

    _floor_arc("ft_arc", -4.00, 0.0, 1.80, 0.0, 360.0, 44)
    _floor_arc("three_arc", hoop.rim_center[0], 0.0, 6.20, 105.0, 255.0, 44)
    _floor_arc("restr_arc", hoop.rim_center[0], 0.0, 1.25, 90.0, 270.0, 24)

    # 2. Architectural sunlit room shell
    end_x, back_x, side_y, ceil_z = 3.25, -8.60, 6.70, 6.90
    _box(
        "wall_end_backing",
        (end_x + 0.14, 0.0, ceil_z * 0.5),
        (0.20, side_y * 2.0 + 0.4, ceil_z),
        mat_acoustic_felt,
    )
    for idx, sy in enumerate(np.linspace(-6.1, 6.1, 37)):
        _box(
            f"end_cedar_slat_{idx}",
            (end_x, float(sy), 3.45),
            (0.11, 0.17, 6.75),
            mat_cedar,
        )
    _box(
        "wall_end_wainscot_cap",
        (end_x - 0.04, 0.0, 0.14),
        (0.18, side_y * 2.0, 0.28),
        mat_wainscot,
    )
    _box(
        "end_brand_backing", (end_x - 0.07, 0.0, 5.28), (0.06, 3.68, 0.96), mat_titanium
    )
    _box(
        "end_brand_plaque",
        (end_x - 0.105, 0.0, 5.28),
        (0.02, 3.56, 0.88),
        mat_brand_plaque,
    )

    for side, y_w, sign in (("pos_y", side_y, 1.0), ("neg_y", -side_y, -1.0)):
        _box(
            f"wall_{side}_upper",
            (-2.65, y_w + sign * 0.15, 4.35),
            (12.4, 0.24, 5.10),
            mat_plaster,
        )
        _box(
            f"wall_{side}_lower",
            (-2.65, y_w + sign * 0.08, 0.90),
            (12.4, 0.24, 1.80),
            mat_wainscot,
        )
        _box(
            f"wall_{side}_trim",
            (-2.65, y_w - sign * 0.04, 1.82),
            (12.4, 0.06, 0.06),
            mat_teal_trim,
        )
        for pi, px in enumerate((-6.8, -3.4, 0.0, 2.8)):
            _box(
                f"pilaster_{side}_{pi}",
                (px, y_w - sign * 0.08, 3.45),
                (0.34, 0.24, 6.90),
                mat_pilaster,
            )
        _box(
            f"brand_frame_{side}",
            (-1.70, y_w - sign * 0.04, 2.55),
            (2.78, 0.05, 0.72),
            mat_titanium,
        )
        _box(
            f"brand_face_{side}",
            (-1.70, y_w - sign * 0.07, 2.55),
            (2.70, 0.02, 0.66),
            mat_brand_plaque,
        )

    for wi, wx in enumerate((-5.10, -1.70, 1.40)):
        win_w = 2.75 if wi < 2 else 2.25
        _box(
            f"win_pane_{wi}",
            (wx, side_y - 0.04, 4.55),
            (win_w, 0.05, 2.65),
            mat_frosted_window,
        )
        _box(
            f"win_frame_top_{wi}",
            (wx, side_y - 0.08, 5.88),
            (win_w + 0.14, 0.10, 0.10),
            mat_mullion,
        )
        _box(
            f"win_frame_bot_{wi}",
            (wx, side_y - 0.08, 3.22),
            (win_w + 0.14, 0.10, 0.10),
            mat_mullion,
        )
        for mi in (-0.33, 0.33):
            _box(
                f"win_mul_{wi}_{mi}",
                (wx + mi * win_w, side_y - 0.08, 4.55),
                (0.06, 0.10, 2.65),
                mat_mullion,
            )
        _box(
            f"win_hmul_{wi}",
            (wx, side_y - 0.08, 4.55),
            (win_w, 0.09, 0.06),
            mat_mullion,
        )

    _box(
        "wall_back_upper",
        (back_x, 0.0, 4.35),
        (0.24, side_y * 2.0 + 0.6, 5.10),
        mat_plaster,
    )
    _box(
        "wall_back_lower",
        (back_x + 0.06, 0.0, 0.90),
        (0.24, side_y * 2.0 + 0.6, 1.80),
        mat_wainscot,
    )
    _box(
        "wall_back_trim",
        (back_x + 0.16, 0.0, 1.82),
        (0.06, side_y * 2.0, 0.06),
        mat_teal_trim,
    )
    _box(
        "studio_ceiling",
        (-2.65, 0.0, ceil_z),
        (12.4, side_y * 2.0 + 0.4, 0.22),
        mat_ceiling,
    )
    for ti, tx in enumerate((-6.8, -3.4, 0.0, 2.6)):
        _box(
            f"ceiling_truss_{ti}",
            (tx, 0.0, ceil_z - 0.26),
            (0.20, side_y * 2.0, 0.30),
            mat_pilaster,
        )

    # 3. Sculpted pro glass hoop system
    bx = hoop.backboard_center[0]
    bz = hoop.backboard_center[2]
    bw = hoop.backboard_width
    bh = hoop.backboard_height
    rim_z = hoop.rim_center[2]
    rim_r = hoop.rim_center_radius
    mast_x = bx + 1.18

    _box(
        "hoop_base_plinth", (mast_x + 0.15, 0.0, 0.10), (1.36, 1.06, 0.20), mat_titanium
    )
    _box("hoop_base_pad", (mast_x + 0.12, 0.0, 0.72), (1.22, 0.94, 1.08), mat_base_pad)
    _box("hoop_base_cap", (mast_x + 0.12, 0.0, 1.29), (1.26, 0.98, 0.06), mat_titanium)
    _box(
        "hoop_base_stripe",
        (mast_x - 0.50, 0.0, 0.72),
        (0.03, 0.82, 0.10),
        mat_teal_trim,
    )
    _box("hoop_mast", (mast_x, 0.0, 2.38), (0.28, 0.28, 2.30), mat_titanium)
    _box("hoop_mast_collar", (mast_x, 0.0, 3.45), (0.34, 0.34, 0.24), mat_brushed_steel)
    _box(
        "hoop_boom",
        (0.5 * (mast_x + bx + 0.08), 0.0, bz + 0.12),
        (mast_x - bx - 0.04, 0.22, 0.20),
        mat_titanium,
    )
    s_dx = (mast_x - 0.12) - (bx + 0.05)
    s_dz = (bz - 0.18) - 2.40
    s_len = math.hypot(s_dx, s_dz)
    s_ang = -math.degrees(math.atan2(s_dx, s_dz))
    s_mx = 0.5 * ((mast_x - 0.12) + (bx + 0.05))
    s_mz = 0.5 * (2.40 + (bz - 0.18))
    for si, sy in enumerate((-0.24, 0.24)):
        _cyl(
            f"hoop_strut_{si}",
            (s_mx, sy, s_mz),
            0.028,
            s_len,
            mat_brushed_steel,
            rot=(0.0, s_ang, 0.0),
        )

    _box("bb_glass", (bx, 0.0, bz), (0.024, bw - 0.06, bh - 0.06), mat_glass)
    ft = 0.042
    _box(
        "bb_frame_top",
        (bx, 0.0, bz + bh * 0.5),
        (0.055, bw + ft, ft),
        mat_brushed_steel,
    )
    _box(
        "bb_frame_bot",
        (bx, 0.0, bz - bh * 0.5 - 0.015),
        (0.068, bw + ft, 0.072),
        mat_titanium,
    )
    _box("bb_frame_l", (bx, bw * 0.5, bz), (0.055, ft, bh), mat_brushed_steel)
    _box("bb_frame_r", (bx, -bw * 0.5, bz), (0.055, ft, bh), mat_brushed_steel)
    fx_front = hoop.backboard_front_x - 0.004
    _box(
        "bb_w_top",
        (fx_front, 0.0, bz + bh * 0.5 - 0.05),
        (0.004, bw - 0.10, 0.042),
        mat_line,
    )
    _box(
        "bb_w_bot",
        (fx_front, 0.0, bz - bh * 0.5 + 0.05),
        (0.004, bw - 0.10, 0.042),
        mat_line,
    )
    _box("bb_w_l", (fx_front, bw * 0.5 - 0.05, bz), (0.004, 0.042, bh - 0.10), mat_line)
    _box(
        "bb_w_r", (fx_front, -bw * 0.5 + 0.05, bz), (0.004, 0.042, bh - 0.10), mat_line
    )
    sq_w, sq_h = 0.59, 0.45
    sq_z = rim_z + 0.15 + sq_h * 0.5 - 0.02
    _box(
        "bb_sq_top", (fx_front, 0.0, sq_z + sq_h * 0.5), (0.005, sq_w, 0.040), mat_line
    )
    _box(
        "bb_sq_bot", (fx_front, 0.0, sq_z - sq_h * 0.5), (0.005, sq_w, 0.040), mat_line
    )
    _box("bb_sq_l", (fx_front, sq_w * 0.5, sq_z), (0.005, 0.040, sq_h), mat_line)
    _box("bb_sq_r", (fx_front, -sq_w * 0.5, sq_z), (0.005, 0.040, sq_h), mat_line)

    sim.add_visual_object(
        VisualObjectCfg(
            uid="hoop_rim_torus",
            init_pos=tuple(float(v) for v in hoop.rim_center),
            shape=_build_torus_mesh(
                rim_r,
                hoop.rim_tube_radius,
                n_major=72,
                n_minor=24,
                visual_material=mat_rim,
            ),
        )
    )
    _box(
        "rim_bracket_plate",
        (fx_front - 0.014, 0.0, rim_z - 0.015),
        (0.032, 0.15, 0.11),
        mat_rim,
    )
    _box(
        "rim_bracket_neck",
        (0.5 * (fx_front + hoop.rim_center[0] + rim_r), 0.0, rim_z),
        (fx_front - (hoop.rim_center[0] + rim_r) + 0.03, 0.09, 0.034),
        mat_rim,
    )

    if include_static_net:
        n_loops = 12
        r_top = hoop.rim_inner_radius
        r_mid = hoop.rim_inner_radius * 0.66
        r_bot = hoop.rim_inner_radius * 0.58
        z_top, z_mid, z_bot = rim_z - 0.012, rim_z - 0.24, rim_z - 0.43
        for i in range(n_loops):
            a0 = 2.0 * math.pi * i / n_loops
            a_next = 2.0 * math.pi * (i + 0.5) / n_loops
            a_prev = 2.0 * math.pi * (i - 0.5) / n_loops
            p_top = np.array(
                [hoop.rim_center[0] + r_top * math.cos(a0), r_top * math.sin(a0), z_top]
            )
            p_m1 = np.array(
                [
                    hoop.rim_center[0] + r_mid * math.cos(a_next),
                    r_mid * math.sin(a_next),
                    z_mid,
                ]
            )
            p_m2 = np.array(
                [
                    hoop.rim_center[0] + r_mid * math.cos(a_prev),
                    r_mid * math.sin(a_prev),
                    z_mid,
                ]
            )
            p_bot = np.array(
                [hoop.rim_center[0] + r_bot * math.cos(a0), r_bot * math.sin(a0), z_bot]
            )
            for seg_tag, pa, pb in (
                ("u1", p_top, p_m1),
                ("u2", p_top, p_m2),
                ("d1", p_m1, p_bot),
                ("d2", p_m2, p_bot),
            ):
                mid = 0.5 * (pa + pb)
                vec = pb - pa
                length = float(np.linalg.norm(vec))
                z_axis = vec / max(length, 1e-6)
                ref = (
                    np.array([1.0, 0.0, 0.0])
                    if abs(z_axis[0]) < 0.8
                    else np.array([0.0, 1.0, 0.0])
                )
                x_axis = np.cross(ref, z_axis)
                x_axis /= np.linalg.norm(x_axis)
                y_axis = np.cross(z_axis, x_axis)
                euler_deg = tuple(
                    float(v)
                    for v in Rotation.from_matrix(
                        np.column_stack([x_axis, y_axis, z_axis])
                    ).as_euler("xyz", degrees=True)
                )
                _cyl(
                    f"static_net_{i}_{seg_tag}",
                    tuple(float(v) for v in mid),
                    0.0038,
                    length,
                    mat_net_cotton,
                    rot=euler_deg,
                )

    # 4. Courtside ball rack & modern oak bench
    rx0, ry0 = 1.65, 3.65
    _box("rack_leg_l", (rx0, ry0 - 0.55, 0.42), (0.04, 0.04, 0.84), mat_titanium)
    _box("rack_leg_r", (rx0, ry0 + 0.55, 0.42), (0.04, 0.04, 0.84), mat_titanium)
    for rz in (0.38, 0.78):
        _box(
            f"rack_rail_f_{rz}",
            (rx0 - 0.11, ry0, rz),
            (0.03, 1.14, 0.03),
            mat_brushed_steel,
        )
        _box(
            f"rack_rail_b_{rz}",
            (rx0 + 0.11, ry0, rz),
            (0.03, 1.14, 0.03),
            mat_brushed_steel,
        )
    for bi, by_off in enumerate((-0.36, 0.0, 0.36)):
        sim.add_visual_object(
            VisualObjectCfg(
                uid=f"rack_ball_top_{bi}",
                init_pos=(rx0, ry0 + by_off, 0.78 + hoop.ball_radius * 0.82),
                shape=SphereCfg(
                    radius=hoop.ball_radius,
                    resolution=28,
                    visual_material=mat_ball_prop,
                ),
            )
        )
    sim.add_visual_object(
        VisualObjectCfg(
            uid="rack_ball_bot_0",
            init_pos=(rx0, ry0 - 0.18, 0.38 + hoop.ball_radius * 0.82),
            shape=SphereCfg(
                radius=hoop.ball_radius, resolution=28, visual_material=mat_ball_prop
            ),
        )
    )
    _box("bench_top", (-2.60, 5.75, 0.45), (2.40, 0.46, 0.06), mat_cedar)
    _box("bench_leg_1", (-3.55, 5.75, 0.22), (0.06, 0.40, 0.44), mat_titanium)
    _box("bench_leg_2", (-1.65, 5.75, 0.22), (0.06, 0.40, 0.44), mat_titanium)


def _draw_broadcast_hud(
    frame: np.ndarray,
    *,
    title: str,
    subtitle: str,
    hand_badge: str,
    status_badge: str,
    status_color: tuple[int, int, int],
    hand_accent: tuple[int, int, int],
) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGBA")
    h, w = frame.shape[:2]
    scale = w / 1920.0
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    f_title = _load_font(max(18, int(30 * scale)))
    f_sub = _load_font(max(14, int(20 * scale)))
    f_badge = _load_font(max(14, int(21 * scale)))

    tw = draw.textbbox((0, 0), title, font=f_title)[2]
    sw = draw.textbbox((0, 0), subtitle, font=f_sub)[2]
    box_w = min(int(w * 0.58), max(tw, sw) + int(62 * scale))
    box_h = int(84 * scale)
    x0 = int(34 * scale)
    y0 = h - box_h - int(24 * scale)
    draw.rounded_rectangle(
        [x0, y0, x0 + box_w, y0 + box_h],
        radius=int(12 * scale),
        fill=(18, 23, 31, 196),
        outline=(255, 255, 255, 42),
        width=max(1, int(2 * scale)),
    )
    draw.rounded_rectangle(
        [
            x0 + int(12 * scale),
            y0 + int(12 * scale),
            x0 + int(19 * scale),
            y0 + box_h - int(12 * scale),
        ],
        radius=int(4 * scale),
        fill=(*hand_accent, 255),
    )
    draw.text(
        (x0 + int(34 * scale), y0 + int(11 * scale)),
        title,
        fill=(246, 249, 252, 255),
        font=f_title,
    )
    draw.text(
        (x0 + int(34 * scale), y0 + int(48 * scale)),
        subtitle,
        fill=(182, 206, 224, 240),
        font=f_sub,
    )

    pad_x = int(22 * scale)
    pill_h = int(46 * scale)
    y_top = int(32 * scale)
    s_w = draw.textbbox((0, 0), status_badge, font=f_badge)[2] + 2 * pad_x
    h_w = draw.textbbox((0, 0), hand_badge, font=f_badge)[2] + 2 * pad_x
    gap = int(14 * scale)
    sx0 = w - int(42 * scale) - s_w
    hx0 = sx0 - gap - h_w

    for px0, pw, text, col, border_col in (
        (hx0, h_w, hand_badge, (240, 246, 252, 255), (*hand_accent, 235)),
        (sx0, s_w, status_badge, (*status_color, 255), (*status_color, 245)),
    ):
        draw.rounded_rectangle(
            [px0, y_top, px0 + pw, y_top + pill_h],
            radius=int(12 * scale),
            fill=(18, 23, 31, 205),
            outline=border_col,
            width=max(2, int(2 * scale)),
        )
        bb = draw.textbbox((0, 0), text, font=f_badge)
        draw.text(
            (
                px0 + (pw - (bb[2] - bb[0])) // 2,
                y_top + (pill_h - (bb[3] - bb[1])) // 2 - int(2 * scale),
            ),
            text,
            fill=col,
            font=f_badge,
        )

    return np.array(Image.alpha_composite(img, ov).convert("RGB"), dtype=np.uint8)


def _encode_mp4(frames: list[np.ndarray], out_mp4: Path, fps: int = 30) -> None:
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read()
    proc.stderr.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {err.decode('utf-8', errors='ignore')}")


def render_hand_studio_demo(
    *,
    hand_tag: str,
    data_dir: Path,
    output_dir: Path,
    width: int = 1920,
    height: int = 1080,
    spp: int = 32,
    lookdev_only: bool = False,
) -> Path | list[Path]:
    """Render the 4-beat sunlit Performance Studio showcase for one hand variant.

    Args:
        hand_tag: ``"native"`` or ``"inspire"``.
        data_dir: Directory containing ``summary.json`` and
            ``{hand_tag}_recordings.npz``.
        output_dir: Directory where MP4 video and keyframe PNGs are written.
        width: Output frame width in pixels.
        height: Output frame height in pixels.
        spp: Offline path-tracing samples per pixel.
        lookdev_only: When ``True``, save only the 5 keyframe look-dev PNGs.

    Returns:
        Path to the rendered MP4 video (or list of saved look-dev PNG paths when
        ``lookdev_only=True``).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    info = summary[hand_tag]
    rec = np.load(data_dir / f"{hand_tag}_recordings.npz", allow_pickle=False)

    g1_path = info["g1_asset_path"]
    robot_pos = tuple(float(v) for v in rec["robot_pos"])
    robot_yaw_deg = float(rec["robot_yaw_deg"][0])
    qpos_iter0 = rec["qpos_iter0"]
    ball_iter0 = rec["ball_iter0"]
    qpos_best = rec["qpos_best"]
    ball_best = rec["ball_best"]
    score_step = int(rec["score_step_best"][0])
    if score_step <= 0:
        score_step = 50

    _, profile = resolve_unitree_g1_source(explicit_path=g1_path)
    joint_names = tuple(profile["robot"]["joint_names"])

    is_inspire = hand_tag == "inspire"
    hand_badge = (
        "INSPIRE HAND · USD ASSEMBLY" if is_inspire else "G1 NATIVE RUBBER HAND"
    )
    hand_accent = (32, 212, 206) if is_inspire else (245, 168, 56)
    best_info = info["best"]
    rad_str = (
        f"{best_info['radial_error_cm']:.2f} cm"
        if best_info["radial_error_cm"] is not None
        else "N/A"
    )
    ang_str = (
        f"{best_info['entry_angle_deg']:.1f}°"
        if best_info["entry_angle_deg"] is not None
        else "N/A"
    )
    is_swish_best = bool(best_info.get("swish"))
    is_scored_best = bool(best_info.get("scored"))
    contact_note = (
        "zero rim/board touch"
        if is_swish_best
        else ("made shot" if is_scored_best else "no qualifying swish")
    )
    swish_sub = (
        f"Radial error {rad_str} · entry {ang_str} · "
        f"rim clearance {best_info['min_rim_clearance_mm']:.1f} mm · {contact_note}"
    )
    arc_badge = (
        "PURE SWISH" if is_swish_best else ("MADE SHOT" if is_scored_best else "MISS")
    )
    arc_badge_color = (
        (46, 232, 148)
        if is_swish_best
        else ((255, 205, 75) if is_scored_best else (245, 92, 86))
    )

    hoop = HoopGeometryCfg()
    textures = ensure_arena_textures()
    sign_cache = output_dir / "studio_textures"

    t0 = time.perf_counter()
    beats_frames: dict[str, list[np.ndarray]] = {"beat1": [], "beat2": [], "beat3": []}
    with SimulationManager(
        SimulationManagerCfg(
            width=width,
            height=height,
            headless=True,
            device="cuda:0",
            num_envs=1,
            arena_space=20.0,
            enable_ground_plane=False,
            physics_cfg=NewtonPhysicsCfg(
                device="cuda:0",
                physics_dt=0.02,
                num_substeps=1,
                use_cuda_graph=False,
                sync_to_renderer=False,
                solver_cfg={"solver_type": "semi_implicit"},
            ),
            render_cfg=build_max_quality_studio_rt_cfg(spp=spp, exposure=0.96),
        )
    ) as sim_a:
        add_performance_studio_lighting(sim_a)
        add_performance_studio_visuals(
            sim_a,
            hoop,
            textures=textures,
            cache_dir=sign_cache,
            include_static_net=True,
        )
        robot_a = sim_a.add_robot(
            RobotCfg(
                uid="unitree_g1",
                fpath=g1_path,
                build_pk_chain=False,
                init_pos=robot_pos,
                init_rot=(0.0, 0.0, robot_yaw_deg),
                control_parts={"locomotion": list(joint_names)},
                asset_physics_mode="overlay",
                root_props=ArticulationRootPropertiesCfg(
                    fixed_base=True, self_collision_enabled=False
                ),
            )
        )
        mat_ball = build_basketball_material(uid="hero_ball_mat_a", textures=textures)
        ball_a = sim_a.add_visual_object(
            VisualObjectCfg(
                uid="basketball",
                init_pos=tuple(float(v) for v in ball_best[0, :3]),
                shape=SphereCfg(
                    radius=hoop.ball_radius, resolution=48, visual_material=mat_ball
                ),
            )
        )
        fx = width * 0.72
        cam_a = sim_a.add_sensor(
            CameraCfg(
                uid="cam_a",
                width=width,
                height=height,
                near=0.05,
                far=60.0,
                intrinsics=(fx, fx, width * 0.5, height * 0.5),
                enable_color=True,
                enable_depth=False,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(-3.15, -6.25, 1.92),
                    target=(-0.72, -0.15, 1.88),
                    up=(0.0, 0.0, 1.0),
                ),
            )
        )
        sim_a.prepare()

        dev = torch.device(sim_a.device)
        dcam = DirectorCamera(cam_a, width, height)
        zero_q = torch.zeros((1, robot_a.dof), dtype=torch.float32, device=dev)

        def _set_state(q_arr: np.ndarray, b_arr: np.ndarray) -> None:
            qt = torch.tensor(q_arr, dtype=torch.float32, device=dev).unsqueeze(0)
            robot_a.set_qpos(qt, target=False)
            robot_a.set_qvel(zero_q, target=False)
            ball_a.set_local_pose(_pose7_to_tensor(b_arr, dev))

        rx, ry, rz = robot_pos
        yaw_rad = math.radians(robot_yaw_deg)
        fwd = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0])
        right_vec = np.array([math.sin(yaw_rad), -math.cos(yaw_rad), 0.0])

        _set_state(qpos_iter0[0], ball_iter0[0])
        dcam.aim((-3.15, -6.25, 1.92), (-0.72, -0.15, 1.88), fov_x_deg=62.0)
        _ = _capture_rgb(sim_a, cam_a)

        # Beat 1: Wide sunlit studio establishing shot — Iter 0 MISS
        n_b1 = 90
        for i in [44] if lookdev_only else range(n_b1):
            u = i / max(1, n_b1 - 1)
            t_step = u * 64.0
            _set_state(
                _interp_qpos(qpos_iter0, t_step), _interp_ball_pose(ball_iter0, t_step)
            )
            eye = np.array([-3.15 + 0.55 * u, -6.25 + 0.25 * u, 1.92 + 0.14 * u])
            tgt = np.array([-0.72 + 0.18 * u, -0.15, 1.88 + 0.08 * u])
            dcam.aim(eye, tgt, fov_x_deg=62.0)
            rgb = _capture_rgb(sim_a, cam_a)[0]
            beats_frames["beat1"].append(
                _draw_broadcast_hud(
                    rgb,
                    title=f"BEFORE OPTIMIZATION · ITER 0 ({info['spot']['label']})",
                    subtitle="Unoptimized initial overhead stroke · physical DexUni rollout",
                    hand_badge=hand_badge,
                    status_badge="ITER 0 · MISS",
                    status_color=(245, 92, 86),
                    hand_accent=hand_accent,
                )
            )

        # Beat 2: 0.10x Ultra-Slow-Mo Hero Hand-Release Close-Up
        n_b2 = 125
        for i in [18, 56] if lookdev_only else range(n_b2):
            u = i / max(1, n_b2 - 1)
            t_step = (u / 0.15) * 0.35 if u < 0.15 else 0.35 + ((u - 0.15) / 0.85) * 7.8
            q_i = _interp_qpos(qpos_best, t_step)
            b_i = _interp_ball_pose(ball_best, t_step)
            _set_state(q_i, b_i)
            hands_anchor = np.array([rx, ry, rz + 0.44]) + 0.22 * fwd
            ball_pt = b_i[:3].astype(np.float64)
            tgt = 0.62 * hands_anchor + 0.38 * ball_pt
            tgt[2] = float(np.clip(tgt[2], rz + 0.44, rz + 0.90))
            ang = math.radians(-30.0 + 52.0 * u)
            rad = 1.62 + 0.36 * u
            cam_dir = math.cos(ang) * right_vec + math.sin(ang) * fwd
            eye = np.array(
                [
                    tgt[0] + rad * cam_dir[0],
                    tgt[1] + rad * cam_dir[1],
                    tgt[2] + 0.04 + 0.08 * u,
                ]
            )
            dcam.aim(eye, tgt, fov_x_deg=48.0)
            rgb = _capture_rgb(sim_a, cam_a)[0]
            beats_frames["beat2"].append(
                _draw_broadcast_hud(
                    rgb,
                    title="DEXUNI GPU ADJOINT · 0.10× HAND-RELEASE CLOSE-UP",
                    subtitle=(
                        "USD-composed InspireHand (palm + 5-fingertip convex contact) · zero scripted velocity"
                        if is_inspire
                        else "Native Unitree G1 rubber hand · 17-DOF B-spline contact release"
                    ),
                    hand_badge=hand_badge,
                    status_badge="DEXUNI ADJOINT",
                    status_color=(42, 206, 245),
                    hand_accent=hand_accent,
                )
            )

        # Beat 3: Sweeping 3/4 wide court arc — Converged PURE SWISH
        n_b3 = 105
        end_step_b3 = min(len(ball_best) - 2, score_step + 12)
        for i in [56] if lookdev_only else range(n_b3):
            u = i / max(1, n_b3 - 1)
            t_step = u * end_step_b3
            _set_state(
                _interp_qpos(qpos_best, t_step), _interp_ball_pose(ball_best, t_step)
            )
            eye = np.array([-3.20 + 0.85 * u, -6.30 + 0.55 * u, 1.94 + 0.28 * u])
            tgt = np.array([-0.72 + 0.45 * u, -0.10, 1.92 + 0.35 * u])
            dcam.aim(eye, tgt, fov_x_deg=62.0)
            rgb = _capture_rgb(sim_a, cam_a)[0]
            beats_frames["beat3"].append(
                _draw_broadcast_hud(
                    rgb,
                    title=f"AFTER DEXUNI ADJOINT · FULL ARC ({info['spot']['label']})",
                    subtitle=swish_sub,
                    hand_badge=hand_badge,
                    status_badge=arc_badge,
                    status_color=arc_badge_color,
                    hand_accent=hand_accent,
                )
            )

    # Pass B: Beat 4 — 0.25x Bullet-Time Live 240 Hz Deformable CableObject Net
    t_start = max(18, score_step - 11)
    p0 = ball_best[t_start, :3].astype(np.float64)
    q0_ball = ball_best[t_start, 3:7].astype(np.float32)
    v0 = ((ball_best[t_start + 1, :3] - ball_best[t_start - 1, :3]) / 0.04).astype(
        np.float32
    )

    beat4_frames: list[np.ndarray] = []
    with SimulationManager(
        SimulationManagerCfg(
            width=width,
            height=height,
            headless=True,
            device="cuda:0",
            num_envs=1,
            arena_space=20.0,
            enable_ground_plane=False,
            physics_cfg=NewtonPhysicsCfg(
                device="cuda:0",
                physics_dt=1.0 / 240.0,
                num_substeps=2,
                use_cuda_graph=False,
                sync_to_renderer=False,
                collision_cfg=None,
                solver_cfg={
                    "solver_type": "dexuni",
                    "vbd_options": {
                        "iterations": 16,
                        "rigid_contact_history": True,
                        "friction_epsilon": 0.002,
                    },
                    "collision_options": {"contact_matching": "latest"},
                },
            ),
            render_cfg=build_max_quality_studio_rt_cfg(spp=spp, exposure=0.96),
        )
    ) as sim_b:
        add_performance_studio_lighting(sim_b)
        add_performance_studio_visuals(
            sim_b,
            hoop,
            textures=textures,
            cache_dir=sign_cache,
            include_static_net=False,
        )
        phys_hoop = HoopGeometryCfg(rim_tube_radius=hoop.rim_tube_radius * 0.85)
        sim_b.add_rigid_object(build_hoop_rim_cfg(DiffShotSceneCfg(hoop=phys_hoop)))
        mat_ball_b = build_basketball_material(uid="hero_ball_mat_b", textures=textures)
        ball_b = sim_b.add_rigid_object(
            RigidObjectCfg(
                uid="hero_basketball",
                body_type="dynamic",
                init_pos=tuple(p0.tolist()),
                shape=SphereCfg(
                    radius=hoop.ball_radius, resolution=48, visual_material=mat_ball_b
                ),
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(mass=hoop.ball_mass),
                    collision_props=NewtonCollisionPropertiesCfg(
                        margin=0.001, gap=0.002
                    ),
                    material_props=NewtonRigidBodyMaterialCfg(
                        dynamic_friction=0.45, ke=2.5e4, kd=200.0
                    ),
                ),
            )
        )
        add_deformable_cable_net(sim_b, hoop)
        cam_b = sim_b.add_sensor(
            CameraCfg(
                uid="cam_b",
                width=width,
                height=height,
                near=0.05,
                far=60.0,
                intrinsics=(fx, fx, width * 0.5, height * 0.5),
                enable_color=True,
                enable_depth=False,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(-1.25, -1.25, 3.16),
                    target=(0.04, 0.0, 2.88),
                    up=(0.0, 0.0, 1.0),
                ),
            )
        )
        sim_b.prepare()

        dev = torch.device(sim_b.device)
        dcam = DirectorCamera(cam_b, width, height)
        ball_b.set_local_pose(
            torch.tensor([[0.0, 0.0, -15.0, 0.0, 0.0, 0.0, 1.0]], device=dev)
        )
        ball_b.set_velocity(
            lin_vel=torch.zeros((1, 3), device=dev),
            ang_vel=torch.zeros((1, 3), device=dev),
        )
        for _ in range(18):
            sim_b.update(step=1)
        dcam.aim((-1.25, -1.25, 3.16), (0.04, 0.0, 2.88), fov_x_deg=44.0)
        _ = _capture_rgb(sim_b, cam_b)

        ball_b.set_local_pose(
            torch.tensor(
                [[p0[0], p0[1], p0[2], q0_ball[0], q0_ball[1], q0_ball[2], q0_ball[3]]],
                dtype=torch.float32,
                device=dev,
            )
        )
        ball_b.set_velocity(
            lin_vel=torch.from_numpy(v0[None, :]).to(device=dev),
            ang_vel=torch.tensor([[0.0, -14.0, 0.0]], dtype=torch.float32, device=dev),
        )

        n_b4 = 120
        for fi in range(n_b4):
            sim_b.update(step=2)
            if lookdev_only and fi != 46:
                continue
            u = fi / max(1, n_b4 - 1)
            ang = math.radians(-148.0 + 44.0 * u)
            r_orb = 1.48 - 0.14 * math.sin(u * math.pi)
            eye = np.array(
                [
                    hoop.rim_center[0] + r_orb * math.cos(ang),
                    hoop.rim_center[1] + r_orb * math.sin(ang),
                    3.16 - 0.22 * u,
                ]
            )
            tgt = np.array([hoop.rim_center[0] + 0.04, 0.0, 2.86 - 0.14 * u])
            dcam.aim(eye, tgt, fov_x_deg=44.0)
            rgb = _capture_rgb(sim_b, cam_b)[0]
            beat4_frames.append(
                _draw_broadcast_hud(
                    rgb,
                    title=(
                        "0.25× BULLET-TIME SWISH · LIVE 240 Hz DEFORMABLE CABLE NET"
                        if is_swish_best
                        else "0.25× BULLET-TIME REPLAY · LIVE 240 Hz DEFORMABLE CABLE NET"
                    ),
                    subtitle=f"12× DexUni CableObject net · {swish_sub}",
                    hand_badge=hand_badge,
                    status_badge="SWISH!" if is_swish_best else arc_badge,
                    status_color=arc_badge_color,
                    hand_accent=hand_accent,
                )
            )

    if lookdev_only:
        stills = [
            (
                output_dir / f"lookdev_{hand_tag}_beat1_miss.png",
                beats_frames["beat1"][0],
            ),
            (
                output_dir / f"lookdev_{hand_tag}_beat2_cradle.png",
                beats_frames["beat2"][0],
            ),
            (
                output_dir / f"lookdev_{hand_tag}_beat2_release.png",
                beats_frames["beat2"][1],
            ),
            (
                output_dir / f"lookdev_{hand_tag}_beat3_arc.png",
                beats_frames["beat3"][0],
            ),
            (output_dir / f"lookdev_{hand_tag}_beat4_swish.png", beat4_frames[0]),
        ]
        paths: list[Path] = []
        for path, img_arr in stills:
            Image.fromarray(img_arr).save(path)
            paths.append(path)
        print(
            f"[{hand_tag}] Lookdev stills saved in {time.perf_counter() - t0:.1f}s -> {output_dir}",
            flush=True,
        )
        return paths

    all_frames = _cross_dissolve(
        beats_frames["beat1"], beats_frames["beat2"], n_blend=10
    )
    all_frames = _cross_dissolve(all_frames, beats_frames["beat3"], n_blend=10)
    all_frames = _cross_dissolve(all_frames, beat4_frames, n_blend=10)
    out_mp4 = output_dir / f"diffshot_g1_{hand_tag}_studio_1080p_rt.mp4"
    _encode_mp4(all_frames, out_mp4, fps=30)

    Image.fromarray(beats_frames["beat1"][44]).save(
        output_dir / f"final_{hand_tag}_beat1_miss.png"
    )
    Image.fromarray(beats_frames["beat2"][18]).save(
        output_dir / f"final_{hand_tag}_beat2_cradle.png"
    )
    Image.fromarray(beats_frames["beat2"][56]).save(
        output_dir / f"final_{hand_tag}_beat2_release.png"
    )
    Image.fromarray(beats_frames["beat3"][56]).save(
        output_dir / f"final_{hand_tag}_beat3_arc.png"
    )
    Image.fromarray(beat4_frames[46]).save(
        output_dir / f"final_{hand_tag}_beat4_swish.png"
    )
    print(
        f"[{hand_tag}] DONE! {len(all_frames)} frames ({len(all_frames) / 30.0:.1f}s @ 30fps) -> "
        f"{out_mp4} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return out_mp4


def build_hands_comparison_sheet(output_dir: Path, *, prefix: str = "final") -> Path:
    """Assemble a 2×4 side-by-side contact sheet comparing Native vs InspireHand.

    Args:
        output_dir: Directory containing ``summary.json`` and rendered stills.
        prefix: Keyframe filename prefix (``"final"`` or ``"lookdev"``).

    Returns:
        Path to the saved ``g1_native_vs_inspire_comparison.png`` contact sheet.
    """
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))

    def _row_title(tag: str, label: str) -> str:
        b = summary[tag]["best"]
        err = (
            f"{b['radial_error_cm']:.2f} cm"
            if b["radial_error_cm"] is not None
            else "N/A"
        )
        return (
            f"{label}  |  {'PURE SWISH' if b['swish'] else 'SHOT'}  "
            f"({err} err · {b['min_rim_clearance_mm']:.1f} mm clearance)"
        )

    rows = [
        (
            _row_title("native", "G1 + Native Rubber Hand"),
            [
                output_dir / f"{prefix}_native_beat2_cradle.png",
                output_dir / f"{prefix}_native_beat2_release.png",
                output_dir / f"{prefix}_native_beat3_arc.png",
                output_dir / f"{prefix}_native_beat4_swish.png",
            ],
        ),
        (
            _row_title("inspire", "G1 + InspireHand (USD Assembly)"),
            [
                output_dir / f"{prefix}_inspire_beat2_cradle.png",
                output_dir / f"{prefix}_inspire_beat2_release.png",
                output_dir / f"{prefix}_inspire_beat3_arc.png",
                output_dir / f"{prefix}_inspire_beat4_swish.png",
            ],
        ),
    ]
    tw, th, pad, hdr = 720, 405, 16, 44
    canvas = Image.new(
        "RGB", (4 * tw + 5 * pad, 2 * (th + hdr) + 3 * pad), (18, 22, 28)
    )
    draw = ImageDraw.Draw(canvas)
    font = _load_font(24)

    for ri, (label, paths) in enumerate(rows):
        y_hdr = pad + ri * (th + hdr + pad)
        accent = (245, 168, 56) if ri == 0 else (32, 212, 206)
        draw.rectangle([pad, y_hdr + 6, pad + 8, y_hdr + hdr - 8], fill=accent)
        draw.text((pad + 20, y_hdr + 8), label, fill=(240, 245, 250), font=font)
        y_img = y_hdr + hdr
        for ci, img_p in enumerate(paths):
            im = (
                Image.open(img_p)
                .convert("RGB")
                .resize((tw, th), Image.Resampling.LANCZOS)
            )
            canvas.paste(im, (pad + ci * (tw + pad), y_img))

    out = output_dir / "g1_native_vs_inspire_comparison.png"
    canvas.save(out, quality=95)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unitree G1 Native Hand vs InspireHand Differentiable DexUni Studio Showcase."
    )
    parser.add_argument("--hand", choices=("native", "inspire", "both"), default="both")
    parser.add_argument(
        "--stage",
        choices=("all", "optimize", "render", "lookdev"),
        default="all",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/diffshot_hands_studio")
    )
    parser.add_argument("--native-iters", type=int, default=115)
    parser.add_argument("--inspire-iters", type=int, default=130)
    parser.add_argument("--num-seeds", type=int, default=4)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--spp", type=int, default=32)
    args = parser.parse_args()

    out_dir = args.output.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hands = ("native", "inspire") if args.hand == "both" else (args.hand,)

    if args.stage in ("all", "optimize"):
        summary_path = out_dir / "summary.json"
        summary: dict[str, Any] = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path.exists()
            else {}
        )
        if "native" in hands:
            native_g1, _ = resolve_unitree_g1_source()
            summary["native"] = optimize_and_validate_hand_variant(
                hand_tag="native",
                g1_asset_path=native_g1,
                output_dir=out_dir,
                enable_multiccd=False,
                use_forward_cuda_graph=True,
                ball_offset=(0.025, 0.032, 0.142),
                num_seeds=args.num_seeds,
                num_iters=args.native_iters,
                lr=0.025,
            )
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if "inspire" in hands:
            inspire_g1 = str(compose_g1_inspire_shooting_usd(out_dir / "usd_cache"))
            summary["inspire"] = optimize_and_validate_hand_variant(
                hand_tag="inspire",
                g1_asset_path=inspire_g1,
                output_dir=out_dir,
                enable_multiccd=True,
                use_forward_cuda_graph=True,
                ball_offset=(0.028, 0.032, 0.152),
                num_seeds=args.num_seeds,
                num_iters=args.inspire_iters,
                lr=0.028,
            )
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.stage in ("all", "render", "lookdev"):
        is_lookdev = args.stage == "lookdev"
        for h in hands:
            render_hand_studio_demo(
                hand_tag=h,
                data_dir=out_dir,
                output_dir=out_dir,
                width=args.width,
                height=args.height,
                spp=args.spp,
                lookdev_only=is_lookdev,
            )
        if args.hand == "both":
            sheet = build_hands_comparison_sheet(
                out_dir, prefix="lookdev" if is_lookdev else "final"
            )
            print(f"[compare] Saved side-by-side contact sheet -> {sheet}", flush=True)


if __name__ == "__main__":
    main()
