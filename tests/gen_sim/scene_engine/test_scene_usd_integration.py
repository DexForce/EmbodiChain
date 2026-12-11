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

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
import zipfile

import numpy as np
import pytest
import trimesh
from PIL import Image
from dexsim.kit.usd import parse_usd

from embodichain.gen_sim.scene_engine.pipeline.utils.scene_usd import (
    _externalize_glb_textures,
    build_scene_usd,
    build_scene_usdz,
)
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    DenoisingCfg,
    RenderCfg,
    UsdImportCfg,
    UsdSourceCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.sim.shapes import MeshCfg

pytestmark = [pytest.mark.requires_sim, pytest.mark.renderer]


@pytest.mark.skipif(
    version("dexsim-engine") == "0.6.0rc2",
    reason=(
        "DexSim 0.6.0rc2 loses GLTF source material indices; temporary skip pending "
        "DexSim !1613 and EmbodiChain source-material mapping adoption."
    ),
)
def test_exported_usd_texture_matches_native_gltf(tmp_path: Path) -> None:
    # An asymmetric atlas detects a vertical inversion; primary colours also
    # avoid colour-space rounding obscuring the orientation comparison.
    pixels = (
        np.array(
            [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 0]]],
            dtype=np.uint8,
        )
        .repeat(32, axis=0)
        .repeat(32, axis=1)
    )
    export_root = tmp_path / "scene_export"
    mesh_root = export_root / "mesh_assets" / "table"
    mesh_root.mkdir(parents=True)
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 0.02))
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=mesh.vertices[:, :2] + 0.5,
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(pixels),
            metallicFactor=0.0,
            roughnessFactor=1.0,
        ),
    )
    mesh.export(mesh_root / "table.glb")
    (export_root / "scene_config.json").write_text(
        json.dumps(
            {
                "format": "embodichain.scene-export/v1",
                "background": [
                    {
                        "uid": "table",
                        "shape": {
                            "shape_type": "Mesh",
                            "fpath": "mesh_assets/table/table.glb",
                        },
                        "body_type": "static",
                        "init_pos": [0.0, 0.0, 0.0],
                        "init_rot": [0.0, 0.0, 0.0],
                        "max_convex_hull_num": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    reference_gltf = _externalize_glb_textures(
        source_glb=mesh_root / "table.glb", destination_root=tmp_path / "reference_gltf"
    )
    usd_path = build_scene_usd(output_root=tmp_path)
    relocated = tmp_path / "relocated package"
    with zipfile.ZipFile(tmp_path / "scene_package.zip") as package:
        package.extractall(relocated)
    deliveries = {
        "usda": usd_path,
        "usdz": build_scene_usdz(scene_usd_path=usd_path),
        "asset_package": relocated / "asset.usda",
    }
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cpu",
            num_envs=1,
            scene_node_capacity=128,
            render_cfg=RenderCfg(
                renderer="hybrid",
                # Compare native texture sampling without DLSS availability or
                # temporal reconstruction affecting this small offscreen target.
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    imported_assets = []
    visuals = {}
    texture_files = []
    camera = item = None
    try:
        visuals["reference"] = sim.add_visual_object(
            VisualObjectCfg(
                uid="gltf_reference",
                shape=MeshCfg(fpath=str(reference_gltf)),
            )
        )
        for delivery, path in deliveries.items():
            source_prim = next(
                mesh.usd.prim_path
                for mesh in parse_usd(str(path)).mesh_objects
                if mesh.name == "table"
            )
            imported = sim.add_usd(
                UsdImportCfg(
                    name=delivery,
                    namespace=delivery,
                    source=UsdSourceCfg(file_path=str(path)),
                )
            )
            for item in imported.values():
                assert item.cfg.source.file_path == str(path)
                imported_assets.append(item)
            visuals[delivery] = sim.add_visual_object(
                VisualObjectCfg(
                    uid=f"export_{delivery}",
                    source=UsdSourceCfg(
                        file_path=str(path), source_prim_path=source_prim
                    ),
                )
            )
            assert visuals[delivery].cfg.source.file_path == str(path)
        camera = sim.add_sensor(
            CameraCfg(
                uid="texture_validation",
                width=128,
                height=128,
                intrinsics=(128.0, 128.0, 64.0, 64.0),
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    # The native glTF importer maps its XY face to world XZ.
                    eye=(0.0, -1.5, 0.0),
                    target=(0.0, 0.0, 0.0),
                    up=(0.0, 0.0, 1.0),
                ),
            )
        )
        sim.prepare()
        for item in imported_assets:
            item.set_visible(False)
        texture_files = [
            Path(material.base_color_map)
            for material in sim._spawn_scene.builder.materials.values()
            if material.base_color_map is not None
            and "embodichain-usdz-textures-" in material.base_color_map
        ]
        assert texture_files
        assert all(path.is_file() for path in texture_files)
        sim.set_ground_plane_visibility(False)
        images = {}
        for label in visuals:
            for name, item in visuals.items():
                item.set_visible(name == label)
            sim.sync_render_state()
            for _ in range(16):
                camera.update()
            image = camera.get_data()["color"][0, :, :, :3].cpu().numpy()
            Image.fromarray(image).save(tmp_path / f"{label}.png")
            images[label] = image.astype(np.float32)
        expected = images.pop("reference")
        foreground = np.ptp(expected, axis=2) > 50.0
        assert (
            foreground.sum() > 200
        ), "The reference must contain a visible coloured atlas."
        # Allow reconstruction noise at edges, while an inverted atlas differs
        # across entire coloured regions by tens of 8-bit levels.
        for label, actual in images.items():
            assert np.abs(actual - expected)[foreground].mean() < 4.0, label
    finally:
        sim.destroy(exit_process=False)
        imported_assets.clear()
        visuals.clear()
        imported = camera = item = None
        SimulationManager.flush_cleanup_queue()
    assert all(not path.exists() for path in texture_files)
