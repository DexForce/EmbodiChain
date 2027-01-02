# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Physical USD and measurement mesh contract for Blender snapshots."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest

from embodichain.cli.main import main
from embodichain.gen_sim.asset_engine.pipeline import _blender


def _run(source: Path, output: Path, *options: str) -> None:
    main(
        [
            "gensim",
            "asset",
            "from-blender",
            "--input",
            str(source),
            "--output",
            str(output),
            *options,
        ]
    )


@pytest.mark.parametrize(
    "options",
    [
        ("--body", "dynamic"),
        ("--body", "dynamic", "--mass-kg", "nan"),
        ("--body", "dynamic", "--mass-kg", "1", "--collision", "triangle_mesh"),
        ("--mass-kg", "1"),
        ("--scale", "0"),
    ],
)
def test_invalid_physics_rejected_before_blender(
    tmp_path: Path, options: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "scene.blend"
    source.touch()
    monkeypatch.setattr(
        _blender, "_run_blender_job", lambda *args: pytest.fail("unexpected worker")
    )
    with pytest.raises(SystemExit) as exc:
        _run(source, tmp_path / "out", *options)
    assert exc.value.code == 2


def test_static_surface_audit_and_failed_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise real USD parsing even in environments without Blender."""
    sdk = pytest.importorskip("dexsim.kit.simready")
    trimesh = pytest.importorskip("trimesh")
    from pxr import Usd, UsdGeom, UsdShade

    source = tmp_path / "tray.blend"
    source.touch()
    bounds = [[-1, -2, 0], [1, 2, 0]]

    def snapshot(operation: str, job: dict[str, Any]) -> dict[str, Any]:
        root = Path(job["output"])
        stage = Usd.Stage.CreateNew(str(root / "usd/asset.usda"))
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        mesh = UsdGeom.Mesh.Define(stage, "/Asset/Floor")
        mesh.CreatePointsAttr([(-1, -2, 0), (1, -2, 0), (0, 2, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        mat = UsdShade.Material.Define(stage, "/Asset/EmptyMaterial")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        stage.GetRootLayer().Save()
        trimesh.Trimesh(
            vertices=[(-1, 0, 2), (1, 0, 2), (0, 0, -2)], faces=[[0, 1, 2]]
        ).export(root / "asset.glb")
        return {"mesh_count": 1, "bounds_m": bounds, "default_material_objects": []}

    monkeypatch.setattr(_blender, "_run_blender_job", snapshot)
    output = tmp_path / "out"
    with pytest.warns(UserWarning, match="manifest.json"):
        _run(source, output, "--friction", "0.37", "--restitution", "0.25")
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["selection"]["fallback_surfaces"] == ["/Asset/EmptyMaterial"]
    moved = output.rename(tmp_path / "moved")
    (obj,) = sdk.parse_ready_usd(moved / "usd/asset.usda").mesh_objects
    assert obj.physics.actor_type.name == "STATIC"
    (floor,) = obj.collisions
    assert floor.approximation.value == "none"
    assert floor.dexsim.static_friction == pytest.approx(0.37)
    assert floor.dexsim.restitution == pytest.approx(0.25)
    # A plane is a valid static surface but has no volume to grasp.
    with pytest.raises(SystemExit):
        _run(source, output, "--body", "dynamic", "--mass-kg", "0.1")
    assert not output.exists()
    bounds[0][0] = -2
    with pytest.raises(SystemExit):
        _run(source, output)
    assert not output.exists()


@pytest.mark.skipif(
    not os.getenv("EMBODICHAIN_BLENDER_EXECUTABLE"),
    reason="requires Blender application",
)
def test_blend_selection_bakes_parent_units_and_reopens_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sdk = pytest.importorskip("dexsim.kit.simready")
    trimesh = pytest.importorskip("trimesh")
    source = tmp_path / "two parts.blend"
    subprocess.run(
        [
            os.environ["EMBODICHAIN_BLENDER_EXECUTABLE"],
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python-expr",
            f"""
import bpy
units=bpy.context.scene.unit_settings
units.system='METRIC'
units.scale_length=0.01
bpy.ops.object.empty_add(location=(50,0,0))
parent=bpy.context.object
for name,offset in [('Body',0),('Handle',4)]:
    bpy.ops.mesh.primitive_cube_add(size=2)
    part=bpy.context.object
    part.name=name
    part.parent=parent
    part.location=(offset,0,5)
    part.scale=(-1,2,3)
bpy.ops.wm.save_as_mainfile(filepath={str(source)!r})
""",
        ],
        check=True,
        timeout=60,
    )
    main(["gensim", "asset", "from-blender", "--input", str(source), "--list-objects"])
    assert json.loads(capsys.readouterr().out)["objects"] == ["Body", "Cube", "Handle"]
    out = tmp_path / "out"
    _run(
        source,
        out,
        "--object",
        "Body",
        "--object",
        "Handle",
        "--body",
        "dynamic",
        "--mass-kg",
        "0.12",
        "--scale",
        "0.5",
        "--package",
    )
    manifest = json.loads((out / "manifest.json").read_text())
    np.testing.assert_allclose(
        manifest["selection"]["pivot_m"], [0.26, 0, 0.025], atol=1e-6
    )
    glb = trimesh.load_scene(out / "asset.glb")
    np.testing.assert_allclose(glb.extents, [0.03, 0.03, 0.02], atol=1e-6)
    with sdk.open_asset_package(
        out / "asset_package.zip", workspace=tmp_path
    ) as unpacked:
        (obj,) = sdk.parse_ready_usd(unpacked / "asset.usda").mesh_objects
        assert obj.physics.mass == pytest.approx(0.12)
        assert len(obj.collisions) == 2
        assert all(c.approximation.value == "convexHull" for c in obj.collisions)
    with pytest.raises(SystemExit):
        _run(source, tmp_path / "missing", "--object", "Body", "--object", "Missing")
    assert not (tmp_path / "missing").exists()
