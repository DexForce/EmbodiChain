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

"""Verify USD conversion and AssetRevision delivery with the DexSim SDK."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
import pytest

from embodichain.gen_sim.asset_engine.pipeline._delivery import (
    convert_glb_to_usd,
    export_asset_revision,
)


@pytest.fixture
def textured_glb(tmp_path: Path) -> Path:
    Image = pytest.importorskip("PIL.Image")
    trimesh = pytest.importorskip("trimesh")
    triangle = trimesh.Trimesh(
        vertices=[(0, 0, 0), (1, 0, 0), (0, 2, 0)], faces=[(0, 1, 2)], process=False
    )
    triangle.visual = trimesh.visual.texture.TextureVisuals(
        uv=[(0, 0), (1, 0), (0, 1)], image=Image.new("RGB", (4, 4), "red")
    )
    scene = trimesh.Scene()
    transform = trimesh.transformations.translation_matrix((0.25, 0.5, 0.75))
    scene.add_geometry(triangle, transform=transform)
    source = tmp_path / "asset.glb"
    scene.export(source, file_type="glb")
    return source


@pytest.mark.parametrize(
    "with_package", [False, True], ids=["usd-only", "asset-revision"]
)
def test_glb_conversion_preserves_local_geometry_and_texture_closure(
    tmp_path: Path, textured_glb: Path, with_package: bool
) -> None:
    sdk = pytest.importorskip("dexsim.kit.simready")
    from pxr import Usd, UsdGeom, UsdUtils

    original = textured_glb.read_bytes()
    output = tmp_path / "usd"
    archive = tmp_path / "asset_package.zip"
    entry = convert_glb_to_usd(
        textured_glb, output, package_path=archive if with_package else None
    )
    assert entry == output / "asset.usda"
    assert textured_glb.read_bytes() == original
    assert not list(output.rglob("*.glb"))
    assert archive.exists() is with_package
    if with_package:
        with ZipFile(archive) as package:
            assert package.read("source/original.glb") == original
            assert "asset.json" in package.namelist()
            report = json.loads(package.read("reports/conversion.json"))
            assert report["input_format"] == "glb"
        with sdk.open_asset_package(archive, workspace=tmp_path) as directory:
            assert sdk.validate_asset_revision(directory) is not None
            packaged = directory / "asset.usda"
            assert Usd.Stage.Open(str(packaged)).GetDefaultPrim().GetPath() == "/Asset"
            _, assets, unresolved = UsdUtils.ComputeAllDependencies(str(packaged))
            assert assets and not unresolved

    relocated = output.rename(tmp_path / "relocated") / entry.name
    stage = Usd.Stage.Open(str(relocated))
    assert stage.GetDefaultPrim().GetPath() == "/Asset"
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y
    assert UsdGeom.GetStageMetersPerUnit(stage) == pytest.approx(1.0)
    (mesh,) = [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)]
    bounds = (
        UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
        )
        .ComputeWorldBound(mesh)
        .ComputeAlignedRange()
    )
    np.testing.assert_allclose(bounds.GetMin(), (0.25, 0.5, 0.75))
    np.testing.assert_allclose(bounds.GetMax(), (1.25, 2.5, 0.75))
    _, assets, unresolved = UsdUtils.ComputeAllDependencies(str(relocated))
    assert not unresolved
    (texture,) = [Path(asset) for asset in assets]
    assert texture.is_relative_to(relocated.parent)
    assert texture.is_file()


def test_glb_conversion_rejects_dependencies_outside_sdk_package(
    tmp_path: Path, textured_glb: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdk = pytest.importorskip("dexsim.kit.simready")
    from pxr import Sdf, Usd

    package_root = tmp_path / "sdk-output"
    package_root.mkdir()
    external = tmp_path / "outside.png"
    external.write_bytes(b"outside")
    stage = Usd.Stage.CreateNew(str(package_root / "asset.usda"))
    stage.DefinePrim("/Asset").CreateAttribute("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(str(external))
    )
    stage.GetRootLayer().Save()

    def convert(source: Path, destination: Path) -> Path:
        return destination

    @contextmanager
    def open_package(package: Path, *, workspace: Path):
        yield package_root

    monkeypatch.setattr(sdk, "convert_asset", convert)
    monkeypatch.setattr(sdk, "open_asset_package", open_package)
    output = tmp_path / "usd"
    with pytest.raises(RuntimeError, match="dependency escapes its package"):
        convert_glb_to_usd(textured_glb, output)
    assert not output.exists()


def test_asset_revision_reopens_with_joint_and_relative_resources_after_relocation(
    tmp_path: Path,
) -> None:
    from dexsim.kit.simready import open_asset_package, validate_asset_revision
    from PIL import Image
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

    source_root = tmp_path / "source"
    (source_root / "parts").mkdir(parents=True)
    (source_root / "textures").mkdir()
    texture = source_root / "textures" / "paint.png"
    Image.new("RGB", (2, 2), (10, 20, 30)).save(texture)

    parts = Usd.Stage.CreateNew(str(source_root / "parts" / "cabinet.usda"))
    root = UsdGeom.Xform.Define(parts, "/Cabinet")
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    base = UsdGeom.Cube.Define(parts, "/Cabinet/Base").GetPrim()
    door = UsdGeom.Cube.Define(parts, "/Cabinet/Door").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(base)
    UsdPhysics.RigidBodyAPI.Apply(door)
    hinge = UsdPhysics.RevoluteJoint.Define(parts, "/Cabinet/Hinge")
    hinge.CreateBody0Rel().SetTargets([base.GetPath()])
    hinge.CreateBody1Rel().SetTargets([door.GetPath()])
    hinge.CreateAxisAttr("Y")
    hinge.CreateLowerLimitAttr(-10.0)
    hinge.CreateUpperLimitAttr(90.0)
    shader = UsdShade.Shader.Define(parts, "/Cabinet/Paint")
    shader.CreateIdAttr("UsdUVTexture")
    shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("../textures/paint.png")
    )
    parts.GetRootLayer().Save()
    source = source_root / "asset.usdc"
    stage = Usd.Stage.CreateNew(str(source))
    stage.GetRootLayer().subLayerPaths = ["parts/cabinet.usda"]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/Cabinet"))
    stage.GetRootLayer().Save()
    (source_root / "unrelated.json").write_text("{}")
    originals = {
        path.relative_to(source_root): path.read_bytes()
        for path in source_root.rglob("*")
        if path.is_file()
    }

    destination = tmp_path / "asset_package.zip"
    assert export_asset_revision(source, destination) == destination
    assert {name: (source_root / name).read_bytes() for name in originals} == originals
    shutil.rmtree(source_root)
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    destination = destination.replace(relocated / destination.name)

    with open_asset_package(destination, workspace=relocated) as extracted:
        assert validate_asset_revision(extracted) is not None
        asset = json.loads((extracted / "asset.json").read_text(encoding="utf-8"))
        assert asset["schema_version"] == "2.0-draft"
        assert asset["asset_kind"] is None
        assert asset["classification"]["status"] == "not_evaluated"
        assert asset["capabilities"] == []
        assert asset["certification"] is None
        assert not (extracted / "unrelated.json").exists()
        texture_path = Path("textures/paint.png")
        texture_record = next(
            row
            for row in asset["representations"]
            if row["relative_path"] == texture_path.as_posix()
        )
        assert texture_record["digest"] == (
            "sha256:" + hashlib.sha256(originals[texture_path]).hexdigest()
        )
        entry = extracted / "asset.usda"
        delivered = Usd.Stage.Open(str(entry))
        assert delivered.GetDefaultPrim().GetPath() == Sdf.Path("/Asset")
        hinge = next(
            UsdPhysics.RevoluteJoint(prim)
            for prim in delivered.Traverse()
            if prim.IsA(UsdPhysics.RevoluteJoint)
        )
        body = delivered.GetPrimAtPath(hinge.GetBody1Rel().GetTargets()[0])
        assert body.GetName() == "Door"
        assert body.HasAPI(UsdPhysics.RigidBodyAPI)
        assert hinge.GetAxisAttr().Get() == "Y"
        assert hinge.GetUpperLimitAttr().Get() == 90.0
        _, assets, unresolved = UsdUtils.ComputeAllDependencies(str(entry))
        assert not unresolved
        assert list(map(Path, assets)) == [extracted / texture_path]


@pytest.mark.parametrize(
    ("relative", "present", "error"),
    [
        ("missing.png", False, "unresolved package dependencies"),
        ("../outside.png", True, "escapes its package"),
    ],
    ids=["unresolved", "external"],
)
def test_asset_revision_fails_before_publication_for_incomplete_closure(
    tmp_path: Path, relative: str, present: bool, error: str
) -> None:
    from pxr import Sdf, Usd, UsdShade

    source_root = tmp_path / "source"
    source_root.mkdir()
    if present:
        (source_root / relative).write_bytes(b"texture")
    source = source_root / "asset.usdc"
    stage = Usd.Stage.CreateNew(str(source))
    texture = UsdShade.Shader.Define(stage, "/Paint")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(relative))
    stage.GetRootLayer().Save()
    destination = tmp_path / "asset_package.zip"

    with pytest.raises(ValueError, match=error):
        export_asset_revision(source, destination)

    assert not destination.exists()
    assert not list(tmp_path.glob("asset-revision-*"))
