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

"""Unit tests for URDF collision decomposition, single-hull/OBB optimization, and audit."""

from __future__ import annotations

import json
import math
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import embodichain.toolkits.acd as acd
from embodichain.toolkits.acd import (
    LinkCollisionAudit,
    URDFCollisionAuditReport,
    URDFCollisionOptimizeCfg,
    URDFModifider,
    generate_urdf_collision_convexes,
)
from embodichain.toolkits.acd._geometry import (
    build_watertight_convex_hull,
    check_closed_manifold,
    read_mesh_triangles,
    rpy_to_rotation_matrix,
    write_binary_stl,
)
from embodichain.toolkits.acd.cli import main as cli_main


def _make_uv_sphere(
    radius: float = 0.02,
    lat_steps: int = 12,
    lon_steps: int = 24,
    dent: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a closed UV-sphere mesh (optionally with a concave dent)."""
    verts: list[list[float]] = [[0.0, 0.0, radius]]
    for i in range(1, lat_steps):
        theta = math.pi * i / lat_steps
        for j in range(lon_steps):
            phi = 2.0 * math.pi * j / lon_steps
            r = radius
            if dent and i == lat_steps // 2 and j < 4:
                r = radius * 0.72
            verts.append(
                [
                    r * math.sin(theta) * math.cos(phi),
                    r * math.sin(theta) * math.sin(phi),
                    r * math.cos(theta),
                ]
            )
    verts.append([0.0, 0.0, -radius])
    v_arr = np.asarray(verts, dtype=np.float64)

    faces: list[list[int]] = []
    # Top cap
    for j in range(lon_steps):
        j_next = (j + 1) % lon_steps
        faces.append([0, 1 + j, 1 + j_next])
    # Middle bands
    for i in range(lat_steps - 2):
        row0 = 1 + i * lon_steps
        row1 = 1 + (i + 1) * lon_steps
        for j in range(lon_steps):
            j_next = (j + 1) % lon_steps
            faces.append([row0 + j, row1 + j, row1 + j_next])
            faces.append([row0 + j, row1 + j_next, row0 + j_next])
    # Bottom cap
    south = len(verts) - 1
    last_row = 1 + (lat_steps - 2) * lon_steps
    for j in range(lon_steps):
        j_next = (j + 1) % lon_steps
        faces.append([south, last_row + j_next, last_row + j])
    return v_arr, np.asarray(faces, dtype=np.int64)


def _make_box_mesh(
    extents: tuple[float, float, float],
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Create a 12-triangle rotated box mesh."""
    hx, hy, hz = extents[0] / 2.0, extents[1] / 2.0, extents[2] / 2.0
    corners = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    rot = rpy_to_rotation_matrix(rpy)
    corners = corners @ rot.T + np.asarray(offset, dtype=np.float64)
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return corners, faces


def _write_ascii_stl(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write a minimal ASCII STL file to verify ASCII parsing."""
    lines = ["solid test_ascii"]
    for a, b, c in faces.tolist():
        lines.append("  facet normal 0 0 0")
        lines.append("    outer loop")
        for idx in (a, b, c):
            vx, vy, vz = vertices[idx]
            lines.append(f"      vertex {vx:.8g} {vy:.8g} {vz:.8g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid test_ascii")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture()
def synthetic_hand_urdf(tmp_path: Path) -> Path:
    """Create a realistic arm+hand synthetic URDF fixture inside ``src_robot/``."""
    src_dir = tmp_path / "src_robot"
    meshes_dir = src_dir / "meshes"
    meshes_dir.mkdir(parents=True)

    sphere_v, sphere_f = _make_uv_sphere(radius=0.03, dent=True)
    write_binary_stl(meshes_dir / "palm_dense.stl", sphere_v, sphere_f)

    box_v, box_f = _make_box_mesh(
        extents=(0.08, 0.03, 0.015),
        rpy=(0.25, -0.35, 0.5),
        offset=(0.01, -0.02, 0.005),
    )
    write_binary_stl(meshes_dir / "finger_box.stl", box_v, box_f)

    cube_v, cube_f = _make_box_mesh((0.01, 0.01, 0.01), offset=(0.02, 0.0, 0.0))
    _write_ascii_stl(meshes_dir / "palm_addon_ascii.stl", cube_v, cube_f)

    arm_v, arm_f = _make_box_mesh((0.1, 0.1, 0.4))
    write_binary_stl(meshes_dir / "arm.stl", arm_v, arm_f)

    urdf_xml = """<?xml version="1.0"?>
<robot name="arm_with_hand">
  <link name="arm_link">
    <inertial>
      <mass value="2.5"/>
      <inertia ixx="1e-2" ixy="0" ixz="0" iyy="1e-2" iyz="0" izz="1e-2"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/arm.stl"/></geometry>
    </visual>
    <collision>
      <geometry><mesh filename="meshes/arm.stl"/></geometry>
    </collision>
  </link>

  <link name="hand_palm">
    <inertial>
      <mass value="0.35"/>
      <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/palm_dense.stl"/></geometry>
    </visual>
    <collision>
      <origin xyz="0.01 -0.02 0.03" rpy="0.1 -0.2 0.3"/>
      <geometry><mesh filename="meshes/palm_dense.stl" scale="0.5 0.5 0.5"/></geometry>
    </collision>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="meshes/palm_addon_ascii.stl"/></geometry>
    </collision>
  </link>

  <link name="hand_finger_proximal">
    <inertial>
      <mass value="0.02"/>
      <inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/finger_box.stl"/></geometry>
    </visual>
  </link>

  <link name="hand_finger_tip">
    <inertial>
      <mass value="1e-7"/>
      <inertia ixx="1e-11" ixy="0" ixz="0" iyy="1e-11" iyz="0" izz="1e-11"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/finger_box.stl"/></geometry>
    </visual>
    <collision>
      <geometry><mesh filename="meshes/finger_box.stl"/></geometry>
    </collision>
  </link>

  <link name="hand_palm_casing">
    <inertial>
      <mass value="0.05"/>
      <inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/palm_dense.stl"/></geometry>
    </visual>
    <collision>
      <geometry><mesh filename="meshes/palm_dense.stl"/></geometry>
    </collision>
  </link>

  <link name="hand_primitive_pad">
    <inertial>
      <mass value="0.01"/>
      <inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/finger_box.stl"/></geometry>
    </visual>
    <collision>
      <geometry><box size="0.02 0.02 0.005"/></geometry>
    </collision>
  </link>

  <link name="hand_finger_excluded">
    <inertial>
      <mass value="0.01"/>
      <inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/finger_box.stl"/></geometry>
    </visual>
    <collision>
      <geometry><mesh filename="meshes/finger_box.stl"/></geometry>
    </collision>
  </link>

  <joint name="arm_to_palm" type="fixed">
    <parent link="arm_link"/>
    <child link="hand_palm"/>
  </joint>
  <joint name="finger_prox_joint" type="revolute">
    <parent link="hand_palm"/>
    <child link="hand_finger_proximal"/>
    <limit lower="0.0" upper="1.5" effort="10" velocity="2"/>
  </joint>
  <joint name="finger_tip_mimic" type="revolute">
    <parent link="hand_finger_proximal"/>
    <child link="hand_finger_tip"/>
    <limit lower="0.0" upper="1.5" effort="10" velocity="2"/>
    <mimic joint="finger_prox_joint" multiplier="0.8" offset="0.0"/>
  </joint>
  <joint name="casing_fixed" type="fixed">
    <parent link="hand_palm"/>
    <child link="hand_palm_casing"/>
  </joint>
  <joint name="pad_fixed" type="fixed">
    <parent link="hand_palm"/>
    <child link="hand_primitive_pad"/>
  </joint>
  <joint name="excluded_fixed" type="fixed">
    <parent link="hand_palm"/>
    <child link="hand_finger_excluded"/>
  </joint>

  <gazebo reference="hand_palm"><mu1>1.0</mu1></gazebo>
  <transmission name="finger_tx"><type>SimpleTransmission</type></transmission>
</robot>
"""
    urdf_path = src_dir / "arm_with_hand.urdf"
    urdf_path.write_text(urdf_xml, encoding="utf-8")
    return urdf_path


def test_single_hull_isolated_staging_filters_mass_and_audit(
    synthetic_hand_urdf: Path, tmp_path: Path
) -> None:
    """Verify single_hull mode, isolated staging, regex filters, mass clamp, and audit."""
    src_dir = synthetic_hand_urdf.parent
    src_files_before = sorted(p.relative_to(src_dir) for p in src_dir.rglob("*"))
    src_bytes_before = synthetic_hand_urdf.read_bytes()

    out_dir = tmp_path / "isolated_out"
    cfg = URDFCollisionOptimizeCfg(
        mode="single_hull",
        output_dir=str(out_dir),
        max_hull_vertices=32,
        hull_tolerance_m=1.5e-4,
        include_links=(r"(?i)(hand|palm|finger)",),
        exclude_links=(r"excluded$",),
        strip_collision_links=(r"_tip$", r"_casing$"),
        min_link_mass_kg=1e-4,
        strip_gazebo_and_transmission=True,
        audit_json_name="audit.json",
    )

    report = generate_urdf_collision_convexes(
        str(synthetic_hand_urdf),
        "arm_with_hand_opt.urdf",
        cfg=cfg,
    )

    # Source directory must remain completely untouched.
    assert (
        sorted(p.relative_to(src_dir) for p in src_dir.rglob("*")) == src_files_before
    )
    assert synthetic_hand_urdf.read_bytes() == src_bytes_before

    assert isinstance(report, URDFCollisionAuditReport)
    assert report.mode == "single_hull"
    assert report.all_active_watertight is True
    assert report.processed_link_count == 5
    assert report.active_collision_link_count == 2
    assert set(report.stripped_collision_links) == {
        "hand_finger_tip",
        "hand_palm_casing",
    }
    assert report.clamped_mass_links == ("hand_finger_tip",)
    assert report.total_faces_before > report.total_faces_after > 0
    assert report.face_reduction_ratio > 1.0
    assert report.preserved_joint_count == 2
    assert report.preserved_mimic_count == 1

    # Audit JSON matches returned dataclass.
    audit_json_path = out_dir / "audit.json"
    assert audit_json_path.is_file()
    assert json.loads(audit_json_path.read_text(encoding="utf-8")) == report.to_dict()

    # Inspect rewritten URDF XML.
    out_urdf = Path(report.output_urdf)
    assert out_urdf == (out_dir / "arm_with_hand_opt.urdf").resolve()
    root = ET.parse(out_urdf).getroot()
    assert root.findall("gazebo") == []
    assert root.findall("transmission") == []

    links_by_name = {el.get("name"): el for el in root.findall("link")}

    # Excluded & non-selected links keep collisions via short relative vis/ symlinks.
    for kept_name in ("arm_link", "hand_finger_excluded"):
        col_mesh = links_by_name[kept_name].find("./collision/geometry/mesh")
        assert col_mesh is not None
        rel_fn = col_mesh.get("filename", "")
        assert rel_fn.startswith("vis/m")
        assert (out_dir / rel_fn).is_file()

    # Stripped links lose <collision> while preserving <visual>.
    for stripped_name in ("hand_finger_tip", "hand_palm_casing"):
        assert links_by_name[stripped_name].findall("collision") == []
        assert links_by_name[stripped_name].find("./visual/geometry/mesh") is not None

    # Micro-mass link clamped with solid-sphere diagonal inertia floor; normal mass kept.
    tip_mass = float(
        links_by_name["hand_finger_tip"].find("./inertial/mass").get("value")
    )
    assert tip_mass == pytest.approx(1e-4)
    tip_inertia = links_by_name["hand_finger_tip"].find("./inertial/inertia")
    for attr in ("ixx", "iyy", "izz"):
        assert float(tip_inertia.get(attr)) >= 1e-8
    casing_mass = float(
        links_by_name["hand_palm_casing"].find("./inertial/mass").get("value")
    )
    assert casing_mass == pytest.approx(0.05)

    # Primitive collision link stays untouched.
    assert (
        links_by_name["hand_primitive_pad"].find("./collision/geometry/box") is not None
    )

    # Single-hull links emit single col/<link>.stl with <= max_hull_vertices & watertight mesh.
    audits_by_name = {item.link_name: item for item in report.links}
    for hull_name in ("hand_palm", "hand_finger_proximal"):
        cols = links_by_name[hull_name].findall("collision")
        assert len(cols) == 1
        children = [child.tag for child in cols[0]]
        assert children == ["origin", "geometry"]
        mesh_el = cols[0].find("./geometry/mesh")
        assert mesh_el is not None
        rel_stl = mesh_el.get("filename", "")
        assert rel_stl == f"col/{hull_name}.stl"
        stl_path = out_dir / rel_stl
        assert stl_path.is_file()
        tris = read_mesh_triangles(stl_path)
        audit = audits_by_name[hull_name]
        assert audit.action == "single_hull"
        assert audit.optimized_vertices <= 32
        assert audit.optimized_faces == len(tris)
        assert audit.watertight is True


def test_single_hull_strict_vertex_budget_below_seed_count() -> None:
    """Verify build_watertight_convex_hull obeys max_vertices even when < 14."""
    verts, _ = _make_uv_sphere(radius=0.05, lat_steps=16, lon_steps=32)
    hull_verts, hull_faces, err_mm, watertight = build_watertight_convex_hull(
        verts, max_vertices=8, tol_m=1e-6
    )
    assert len(hull_verts) <= 8
    assert len(hull_faces) >= 4
    assert watertight is True
    assert check_closed_manifold(hull_faces) is True
    assert err_mm >= 0.0


def test_obb_mode_pure_numpy_and_accurate_extents(
    synthetic_hand_urdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify OBB mode works without scipy and recovers rotated box dimensions."""
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.spatial", None)

    out_dir = tmp_path / "obb_out"
    report = generate_urdf_collision_convexes(
        str(synthetic_hand_urdf),
        "arm_with_hand_obb.urdf",
        mode="obb",
        output_dir=str(out_dir),
        include_links=[r"^hand_finger_proximal$", r"^hand_primitive_pad$"],
    )

    assert report.mode == "obb"
    assert report.active_collision_link_count == 1
    assert report.all_active_watertight is True
    audits = {a.link_name: a for a in report.links}
    assert audits["hand_finger_proximal"].action == "obb"
    assert audits["hand_finger_proximal"].optimized_faces == 12
    assert audits["hand_finger_proximal"].optimized_vertices == 8
    assert audits["hand_primitive_pad"].action == "kept"

    root = ET.parse(report.output_urdf).getroot()
    prox = next(
        el for el in root.findall("link") if el.get("name") == "hand_finger_proximal"
    )
    box_el = prox.find("./collision/geometry/box")
    assert box_el is not None
    extents = sorted(float(v) for v in box_el.get("size", "").split())
    assert extents == pytest.approx([0.015, 0.03, 0.08], abs=1e-4)

    # Gazebo tags stay when strip_gazebo_and_transmission=False (default).
    assert len(root.findall("gazebo")) == 1
    assert len(root.findall("transmission")) == 1


def test_config_validation_rejects_invalid_inputs() -> None:
    """Verify URDFCollisionOptimizeCfg catches invalid values on initialization."""
    valid_cfg = URDFCollisionOptimizeCfg()
    valid_cfg.validate()
    assert valid_cfg.to_dict()["mode"] == "coacd"

    with pytest.raises(ValueError, match="Unsupported mode"):
        URDFCollisionOptimizeCfg(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_convex_hull_num"):
        URDFCollisionOptimizeCfg(max_convex_hull_num=0)
    with pytest.raises(ValueError, match="max_hull_vertices"):
        URDFCollisionOptimizeCfg(max_hull_vertices=3)
    with pytest.raises(ValueError, match="hull_tolerance_m"):
        URDFCollisionOptimizeCfg(hull_tolerance_m=-1e-4)
    with pytest.raises(ValueError, match="min_link_mass_kg"):
        URDFCollisionOptimizeCfg(min_link_mass_kg=-0.1)
    with pytest.raises(ValueError, match="scale"):
        URDFCollisionOptimizeCfg(scale=(1.0, 0.0, 1.0))


def test_has_mesh_checks_file_existence(synthetic_hand_urdf: Path) -> None:
    """Regression test: URDFModifider.has_mesh must return False for missing files."""
    mod = URDFModifider(str(synthetic_hand_urdf))

    existing_col = ET.fromstring(
        '<collision><geometry><mesh filename="meshes/arm.stl"/></geometry></collision>'
    )
    missing_col = ET.fromstring(
        '<collision><geometry><mesh filename="meshes/does_not_exist.stl"/></geometry></collision>'
    )
    box_col = ET.fromstring(
        '<collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>'
    )

    assert mod.has_mesh(existing_col) is True
    assert mod.has_mesh(missing_col) is False
    assert mod.has_mesh(box_col) is False
    assert mod.has_mesh(None) is False


def test_coacd_mode_backward_compatible_signature_with_stub(
    synthetic_hand_urdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify legacy CoACD call signature and Collision/ layout via lightweight stubs."""

    class _FakeMesh:
        def __init__(self, n_faces: int, n_verts: int) -> None:
            self.triangle = {"indices": list(range(n_faces))}
            self.vertex = {"positions": list(range(n_verts))}

    fake_o3d = types.ModuleType("open3d")
    fake_o3d.t = types.SimpleNamespace(
        io=types.SimpleNamespace(read_triangle_mesh=lambda _path: _FakeMesh(100, 60))
    )

    captured_hull_limits: list[int] = []

    def _fake_coacd(_mesh, max_convex_hull_num: int = 8):
        captured_hull_limits.append(max_convex_hull_num)
        return None, [_FakeMesh(20, 12), _FakeMesh(18, 11)]

    def _fake_mesh_list_to_file(save_path: str, mesh_list) -> None:
        Path(save_path).write_text(f"# stub {len(mesh_list)} hulls\n", encoding="utf-8")

    fake_dexsim = types.ModuleType("dexsim")
    fake_kit = types.ModuleType("dexsim.kit")
    fake_meshproc = types.ModuleType("dexsim.kit.meshproc")
    fake_conv = types.ModuleType("dexsim.kit.meshproc.convex_decomposition")
    fake_conv.convex_decomposition_coacd = _fake_coacd
    fake_util = types.ModuleType("dexsim.kit.meshproc.utility")
    fake_util.mesh_list_to_file = _fake_mesh_list_to_file

    monkeypatch.setitem(sys.modules, "open3d", fake_o3d)
    monkeypatch.setitem(sys.modules, "dexsim", fake_dexsim)
    monkeypatch.setitem(sys.modules, "dexsim.kit", fake_kit)
    monkeypatch.setitem(sys.modules, "dexsim.kit.meshproc", fake_meshproc)
    monkeypatch.setitem(
        sys.modules, "dexsim.kit.meshproc.convex_decomposition", fake_conv
    )
    monkeypatch.setitem(sys.modules, "dexsim.kit.meshproc.utility", fake_util)

    report = generate_urdf_collision_convexes(
        str(synthetic_hand_urdf),
        "legacy_coacd.urdf",
        max_convex_hull_num=4,
    )

    assert report.mode == "coacd"
    assert captured_hull_limits and all(n == 4 for n in captured_hull_limits)
    assert (synthetic_hand_urdf.parent / "legacy_coacd.urdf").is_file()
    assert (synthetic_hand_urdf.parent / "Collision" / "arm_auto_convex.obj").is_file()
    coacd_audits = [a for a in report.links if a.action == "coacd"]
    assert len(coacd_audits) >= 4
    assert all(a.hull_count == 2 for a in coacd_audits)


def test_cli_decompose_urdf_end_to_end(
    synthetic_hand_urdf: Path, tmp_path: Path
) -> None:
    """Verify ``embodichain.toolkits.acd.cli.main`` parses new flags and runs cleanly."""
    out_dir = tmp_path / "cli_out"
    cli_main(
        [
            "--urdf_path",
            str(synthetic_hand_urdf),
            "--output_urdf_name",
            "cli_obb.urdf",
            "--output_dir",
            str(out_dir),
            "--mode",
            "obb",
            "--include_links",
            r"^hand_",
            "--strip_collision_links",
            r"_tip$",
            "--min_link_mass_kg",
            "1e-4",
            "--strip_gazebo_and_transmission",
            "--audit_json",
            "cli_audit.json",
        ]
    )

    assert (out_dir / "cli_obb.urdf").is_file()
    audit = json.loads((out_dir / "cli_audit.json").read_text(encoding="utf-8"))
    assert audit["mode"] == "obb"
    assert audit["stripped_collision_links"] == ["hand_finger_tip"]
    assert audit["clamped_mass_links"] == ["hand_finger_tip"]


def test_package_lazy_exports_match_public_api() -> None:
    """Verify ``embodichain.toolkits.acd`` lazy ``__getattr__`` exports."""
    expected = {
        "LinkCollisionAudit",
        "URDFCollisionAuditReport",
        "URDFCollisionOptimizeCfg",
        "URDFModifider",
        "generate_urdf_collision_convexes",
    }
    assert set(acd.__all__) == expected
    assert acd.LinkCollisionAudit is LinkCollisionAudit
    assert acd.URDFCollisionAuditReport is URDFCollisionAuditReport
    assert acd.URDFCollisionOptimizeCfg is URDFCollisionOptimizeCfg
    assert acd.URDFModifider is URDFModifider
    assert acd.generate_urdf_collision_convexes is generate_urdf_collision_convexes
    with pytest.raises(AttributeError):
        getattr(acd, "nonexistent_symbol")
