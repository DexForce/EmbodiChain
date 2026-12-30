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

"""Regression tests for URDF collision conversion and resource references."""

from __future__ import annotations

import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from embodichain.toolkits.acd import (
    CollisionOptimizationResult,
    URDFCollisionOptimizeCfg,
    URDFModifider,
)
from embodichain.toolkits.acd import generate_urdf_collision_convexes as generate
from embodichain.toolkits.acd._geometry import build_watertight_convex_hull


def _box(path: Path, size: tuple[float, float, float] = (0.01, 0.01, 0.01)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=size).export(path)


def _mesh_path(urdf: Path, element: ET.Element) -> Path:
    return urdf.parent / element.find("geometry/mesh").attrib["filename"]


@pytest.fixture
def robot(tmp_path: Path) -> Path:
    source = tmp_path / "robot" / "arm.urdf"
    _box(source.parent / "part.stl", (0.08, 0.04, 0.02))
    source.write_text("""<robot name="arm">
      <link name="arm"><inertial><mass value="2.5"/></inertial>
        <collision><geometry><mesh filename="part.stl"/></geometry></collision></link>
      <link name="hand"><inertial><mass value="0.3"/></inertial>
        <visual><origin xyz="0.1 0 0" rpy="0 0 0.5"/>
          <geometry><mesh filename="part.stl" scale="0.5 1 0.5"/></geometry></visual></link>
      <link name="hand_tip"><inertial><mass value="1e-7"/></inertial>
        <visual><geometry><mesh filename="part.stl"/></geometry></visual>
        <collision><geometry><mesh filename="part.stl"/></geometry></collision></link>
      <link name="hand_sensor"><inertial><mass value="0.1"/></inertial>
        <collision><geometry><mesh filename="part.stl"/></geometry></collision></link>
      <joint name="rotate" type="continuous"><parent link="arm"/><child link="hand"/></joint>
      <joint name="tip" type="continuous"><parent link="hand"/><child link="hand_tip"/>
        <mimic joint="rotate" multiplier="0.8"/></joint>
      <joint name="sensor" type="fixed"><parent link="hand"/><child link="hand_sensor"/></joint>
      <gazebo reference="hand"/><transmission name="motor"/>
    </robot>""")
    return source


def test_filters_preserve_unselected_inertia_visuals_and_joints(
    robot: Path, tmp_path: Path
) -> None:
    cfg = URDFCollisionOptimizeCfg(
        mode="single_hull",
        output_dir=tmp_path / "out",
        include_links="^hand",
        exclude_links="_sensor$",
        strip_collision_links="_tip$",
        recompute_inertia=True,
    )
    before = {p: p.read_bytes() for p in robot.parent.iterdir()}
    result = generate(robot, "arm.urdf", cfg=cfg)
    assert {p: p.read_bytes() for p in robot.parent.iterdir()} == before
    assert isinstance(result, CollisionOptimizationResult)
    assert result.processed_links == ["hand"]
    assert result.stripped_links == ["hand_tip"]
    assert result.hull_count == 1
    assert result.original_faces == result.optimized_faces == 12
    assert result.max_error_mm == pytest.approx(0, abs=1e-6)
    output = Path(result.output_path)
    root = ET.parse(output)
    for name, mass in [("arm", "2.5"), ("hand_sensor", "0.1"), ("hand_tip", "1e-7")]:
        link = root.find(f"link[@name='{name}']")
        assert link.find("inertial/mass").get("value") == mass
        if name == "hand_tip":
            assert link.find("collision") is None
            assert _mesh_path(output, link.find("visual")).samefile(
                robot.parent / "part.stl"
            )
        else:
            assert _mesh_path(output, link.find("collision")).samefile(
                robot.parent / "part.stl"
            )
    hand = root.find("link[@name='hand']")
    hull = trimesh.load(_mesh_path(output, hand.find("collision")))
    assert hull.is_volume
    assert hull.center_mass == pytest.approx([0.1, 0, 0], abs=1e-7)
    assert float(hand.find("inertial/mass").get("value")) == pytest.approx(
        0.04 * 0.04 * 0.01
    )
    assert len(root.findall("joint")) == 3
    assert root.find("joint/mimic").attrib == {"joint": "rotate", "multiplier": "0.8"}
    assert root.find("gazebo") is not None and root.find("transmission") is not None


@pytest.mark.parametrize("budget", [4, 8])
def test_hull_budget_produces_a_solid(tmp_path: Path, budget: int) -> None:
    source = tmp_path / "ball.urdf"
    # The four axis extremes of a sphere can be coplanar.
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.05)
    sphere.export(tmp_path / "ball.stl")
    source.write_text("""<robot name="ball"><link name="ball">
      <collision><geometry><mesh filename="ball.stl"/></geometry></collision>
    </link></robot>""")
    result = generate(source, "out.urdf", mode="single_hull", max_hull_vertices=budget)
    hull = trimesh.load(
        _mesh_path(source, ET.parse(result.output_path).find("link/collision"))
    )
    assert hull.is_volume and hull.is_convex
    assert 4 <= len(hull.vertices) <= budget
    assert result.original_faces == len(sphere.faces)
    assert result.optimized_faces == len(hull.faces)
    assert result.max_error_mm > 0


def test_single_hull_rejects_planar_input() -> None:
    square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    with pytest.raises(ValueError, match="non-coplanar"):
        build_watertight_convex_hull(square)


def test_obb_reads_ascii_stl_without_geometry_backends(
    robot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = trimesh.creation.box(extents=(0.08, 0.03, 0.02))
    box.export(robot.parent / "part.stl", file_type="stl_ascii")
    for module in ("scipy", "scipy.spatial", "trimesh", "open3d", "dexsim"):
        monkeypatch.setitem(sys.modules, module, None)
    result = generate(
        robot, "obb.urdf", mode="obb", include_links="^hand$", recompute_inertia=True
    )
    hand = ET.parse(result.output_path).find("link[@name='hand']")
    size = hand.find("collision/geometry/box").get("size")
    assert sorted(map(float, size.split())) == pytest.approx([0.01, 0.03, 0.04])
    assert float(hand.find("inertial/mass").get("value")) == pytest.approx(
        0.04 * 0.03 * 0.01
    )
    assert result.hull_count == result.optimized_faces == 0
    assert result.max_error_mm is None


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "other"},
        {"max_convex_hull_num": 0},
        {"max_hull_vertices": 3},
        {"max_hull_vertices": math.inf},
        {"scale": [1, math.nan, 1]},
        {"scale": [1, 1, 0]},
        {"scale": [math.inf, 1, 1]},
    ],
)
def test_invalid_config(options: dict) -> None:
    with pytest.raises(ValueError):
        URDFCollisionOptimizeCfg(**options)


def test_has_mesh_checks_source_file(robot: Path) -> None:
    modifier = URDFModifider(robot)
    collision = modifier.root.find("link/collision")
    assert modifier.has_mesh(collision)
    collision.find("geometry/mesh").set("filename", "missing.stl")
    assert not modifier.has_mesh(collision)
    assert not modifier.has_mesh(None)


def test_coacd_legacy_layout_and_retained_collisions(
    robot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only the first collision goes through CoACD. The second must still resolve.
    root = ET.parse(robot)
    arm = root.find("link")
    arm.append(
        ET.fromstring(
            '<collision><geometry><mesh filename="other.stl"/></geometry></collision>'
        )
    )
    _box(robot.parent / "other.stl")
    root.write(robot)
    mesh = SimpleNamespace(triangle={"indices": range(12)})
    limits = []

    def decompose(mesh, max_convex_hull_num):
        limits.append(max_convex_hull_num)
        return True, [mesh, mesh]

    def save(save_path, mesh_list):
        Path(save_path).write_text(f"# {len(mesh_list)} hulls")

    io = SimpleNamespace(read_triangle_mesh=lambda path: mesh)
    monkeypatch.setitem(
        sys.modules, "open3d", SimpleNamespace(t=SimpleNamespace(io=io))
    )
    monkeypatch.setitem(
        sys.modules,
        "dexsim.kit.meshproc.convex_decomposition",
        SimpleNamespace(convex_decomposition_coacd=decompose),
    )
    monkeypatch.setitem(
        sys.modules,
        "dexsim.kit.meshproc.utility",
        SimpleNamespace(mesh_list_to_file=save),
    )

    legacy = generate(robot, "legacy.urdf", 4, False, None)
    assert limits == [4] * 4
    assert (robot.parent / "Collision/part_auto_convex.obj").is_file()
    assert legacy.hull_count == 8
    result = generate(robot, "copy.urdf", output_dir=tmp_path, include_links="^arm$")
    out = Path(result.output_path)
    first, second = ET.parse(out).findall("link[@name='arm']/collision")
    assert _mesh_path(out, first).read_text() == "# 2 hulls"
    assert _mesh_path(out, second).samefile(robot.parent / "other.stl")
    assert result.original_faces == 12 and result.optimized_faces == 24


@pytest.mark.parametrize("mode", ["obb", "single_hull"])
def test_mixed_collisions_preserve_primitives_and_combine_inertia(
    tmp_path: Path, mode: str
) -> None:
    # A 90-degree rotation puts the long side along Y. The sphere has its
    # own center, so each mass also contributes a parallel-axis term.
    _box(tmp_path / "bar.stl", (0.08, 0.04, 0.02))
    source = tmp_path / "mixed.urdf"
    source.write_text(f"""<robot name="test"><link name="bar">
      <collision><origin xyz="0.1 0 0" rpy="0 0 {math.pi/2}"/>
        <geometry><mesh filename="bar.stl"/></geometry></collision>
      <collision name="pad"><origin xyz="0.2 0 0"/>
        <geometry><sphere radius="0.01"/></geometry></collision>
    </link></robot>""")
    result = generate(source, "out.urdf", mode=mode, recompute_inertia=True)
    link = ET.parse(result.output_path).find("link")
    assert len(link.findall("collision")) == 2
    assert link.find("collision[@name='pad']/geometry/sphere").get("radius") == "0.01"
    bar = 0.08 * 0.04 * 0.02
    pad = 4 * math.pi * 0.01**3 / 3
    mass = bar + pad
    center = (bar * 0.1 + pad * 0.2) / mass
    assert float(link.find("inertial/mass").get("value")) == pytest.approx(mass)
    com = np.fromstring(link.find("inertial/origin").get("xyz"), sep=" ")
    assert com == pytest.approx([center, 0, 0], abs=1e-7)
    tensor = link.find("inertial/inertia")
    pad_i = 0.4 * pad * 0.01**2
    shift = bar * (0.1 - center) ** 2 + pad * (0.2 - center) ** 2
    assert float(tensor.get("ixx")) == pytest.approx(
        bar * (0.08**2 + 0.02**2) / 12 + pad_i, abs=1e-13
    )
    assert float(tensor.get("iyy")) == pytest.approx(
        bar * (0.04**2 + 0.02**2) / 12 + pad_i + shift, abs=1e-13
    )


def test_scale_all_meshes_before_fitting(tmp_path: Path) -> None:
    _box(tmp_path / "cube.stl")
    source = tmp_path / "two.urdf"
    shapes = "".join(
        f'<{tag}><origin xyz="{x} 0 0"/><geometry><mesh filename="cube.stl"/></geometry></{tag}>'
        for tag in ("visual", "collision")
        for x in (0, 0.1)
    )
    source.write_text(f'<robot name="test"><link name="pair">{shapes}</link></robot>')
    result = generate(source, "scaled.urdf", mode="single_hull", scale=(2, 2, 2))
    root = ET.parse(result.output_path)
    hull = trimesh.load(_mesh_path(source, root.find("link/collision")))
    assert hull.bounds[:, 0] == pytest.approx((-0.01, 0.21))
    visuals = root.findall("link/visual")
    assert visuals[1].find("origin").get("xyz") == "0.2 0 0"
    for item in visuals:
        path = tmp_path / item.find("geometry/mesh").get("filename")
        assert trimesh.load(path).extents[0] == pytest.approx(0.02)


def test_hull_names_protect_inputs_and_distinct_links(tmp_path: Path) -> None:
    original = tmp_path / "Collision/arm_pad.stl"
    _box(original)
    before = original.read_bytes()
    source = tmp_path / "arm.urdf"
    source.write_text("""<robot name="arm">
      <link name="arm_pad">
        <visual><geometry><mesh filename="Collision/arm_pad.stl"/></geometry></visual>
        <collision><origin xyz="0.1 0 0"/>
          <geometry><mesh filename="Collision/arm_pad.stl"/></geometry></collision>
      </link>
      <link name="arm/pad"><collision><origin xyz="0.2 0 0"/>
        <geometry><mesh filename="Collision/arm_pad.stl"/></geometry></collision></link>
      <joint name="fixed" type="fixed"><parent link="arm_pad"/><child link="arm/pad"/></joint>
    </robot>""")
    result = generate(source, "out.urdf", mode="single_hull")
    # Reusing the output folder with another vertex budget must not redirect
    # either collision in the first URDF.
    generate(source, "small.urdf", mode="single_hull", max_hull_vertices=4)
    assert original.read_bytes() == before
    for elem, x in zip(
        ET.parse(result.output_path).findall("link/collision"), (0.1, 0.2), strict=True
    ):
        mesh = trimesh.load(_mesh_path(source, elem))
        assert len(mesh.vertices) == 8
        assert mesh.bounds[0, 0] == pytest.approx(x - 0.005)


def test_reused_output_rebases_mesh_and_texture_without_overwriting(
    tmp_path: Path,
) -> None:
    # The output is a parent of the source and contains a stale same-name mesh.
    src = tmp_path / "robot"
    _box(tmp_path / "part.stl", (0.04,) * 3)
    occupied = tmp_path / "vis/m0.stl"
    occupied.parent.mkdir()
    occupied.write_bytes(b"pre-existing asset")
    for index in (1, 2):
        folder = src / str(index)
        _box(folder / "part.stl", (0.01 * index,) * 3)
        (folder / "paint.png").write_bytes(b"texture")
        source = folder / "part.urdf"
        source.write_text("""<robot name="test"><link name="part">
          <visual><geometry><mesh filename="part.stl"/></geometry>
            <material name="paint"><texture filename="paint.png"/></material></visual>
          <collision><geometry><mesh filename="part.stl"/></geometry></collision>
        </link></robot>""")
        generate(str(source), f"out{index}.urdf", mode="obb", output_dir=str(tmp_path))
    assert occupied.read_bytes() == b"pre-existing asset"
    for index in (1, 2):
        root = ET.parse(tmp_path / f"out{index}.urdf")
        for tag, name in (("mesh", "part.stl"), ("texture", "paint.png")):
            ref = Path(root.find(f".//{tag}").get("filename"))
            assert not ref.is_absolute()
            assert (tmp_path / ref).samefile(src / str(index) / name)
        size = np.fromstring(root.find(".//box").get("size"), sep=" ")
        assert size == pytest.approx([0.01 * index] * 3)


def test_invalid_destination_before_conversion(robot: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="output"):
        generate(robot, "../escape.urdf", mode="single_hull", output_dir=out)
    assert not out.exists()
    for name in [robot.name, "part.stl"]:
        with pytest.raises(ValueError, match="overwrite"):
            generate(robot, name, mode="single_hull")
    assert not (robot.parent / "Collision").exists()


def test_missing_retained_resource_does_not_replace_output(
    robot: Path, tmp_path: Path
) -> None:
    existing = tmp_path / "out.urdf"
    existing.write_text('<robot name="original"/>')
    document = ET.parse(robot)
    document.find("link/collision/geometry/mesh").set("filename", "missing.stl")
    document.write(robot)
    with pytest.raises(FileNotFoundError, match="missing.stl"):
        generate(robot, existing.name, mode="obb", output_dir=tmp_path)
    assert existing.read_text() == '<robot name="original"/>'


def test_module_cli_converts_and_reports(robot: Path, tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "embodichain.toolkits.acd.cli",
            "--urdf_path",
            str(robot),
            "--mode",
            "obb",
            "--output_dir",
            str(tmp_path),
            "--include_links",
            "^hand$",
            "--include_links",
            "_tip$",
            "--strip_collision_links",
            "_tip$",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    output = tmp_path / "articulation_acd.urdf"
    root = ET.parse(output)
    assert str(output) in result.stdout and "12 mesh triangles" in result.stdout
    assert root.find("link[@name='hand']/collision/geometry/box") is not None
    assert root.find("link[@name='hand_tip']/collision") is None
    assert root.find("link[@name='arm']/collision/geometry/mesh") is not None
