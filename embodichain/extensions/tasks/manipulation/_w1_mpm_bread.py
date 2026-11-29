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

"""Use the tutorial's textured loaf for W1's two measured fractures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import dexsim
import numpy as np
from pxr import Usd, UsdGeom, UsdShade
from scipy.spatial import cKDTree
import torch
from trimesh.intersections import slice_faces_plane
import warp as wp

from embodichain.data import get_data_path
from embodichain.lab.sim.material import VisualMaterialCfg

__all__ = ["with_bread_skin"]

_PHASES = (
    {"intact_crust"},
    {"slice_crust", "slice_crumb", "loaf_crust", "loaf_crumb"},
    {
        "slice_crust",
        "slice_crumb",
        "middle_crust",
        "loaf_crumb",
        "middle_second_crumb",
        "end_crust",
        "end_crumb",
    },
)


class _BreadAssets:
    def __init__(self) -> None:
        manifest_path = Path(
            get_data_path("DexUniMpmDemoAssets/manifest.json")
        ).resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["schema_version"] != 1:
            raise ValueError("Unsupported bread asset manifest revision.")
        self.root = manifest_path.parent
        self.spec = manifest["scenes"]["bread_cut"]
        self.stage = Usd.Stage.Open(str(self.path("scene")))
        if (
            UsdGeom.GetStageMetersPerUnit(self.stage) != 1
            or UsdGeom.GetStageUpAxis(self.stage) != UsdGeom.Tokens.z
        ):
            raise ValueError("The bread asset must use metres and Z-up.")
        self.pose = np.asarray(self.spec["pose"], dtype=np.float32)
        with np.load(self.path("material_points"), allow_pickle=False) as data:
            self.positions = data["positions"]

    def path(self, key: str) -> Path:
        path = (self.root / self.spec[key]).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(f"Invalid bread asset path for {key!r}: {path}")
        return path


def _preview_material(prim: Usd.Prim, uid: str) -> VisualMaterialCfg:
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    shader, _, _ = material.ComputeSurfaceSource()
    color = shader.GetInput("diffuseColor")
    texture_source = color.GetConnectedSource()
    texture = None
    if texture_source is None:
        rgb = list(color.Get())
    else:
        image = UsdShade.Shader(texture_source[0].GetPrim())
        texture = image.GetInput("file").Get().resolvedPath
        if not texture:
            raise FileNotFoundError(
                f"Texture for {prim.GetPath()} could not be resolved."
            )
        rgb = [1.0, 1.0, 1.0]
    return VisualMaterialCfg(
        uid=uid,
        base_color=[*rgb, 1.0],
        base_color_texture=texture,
        metallic=shader.GetInput("metallic").Get(),
        roughness=shader.GetInput("roughness").Get(),
    )


class _Surface(NamedTuple):
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray

    def shifted(self, offset: np.ndarray) -> _Surface:
        return _Surface(self.vertices + offset, self.faces, self.uv)

    def clipped(self, plane_y: float, direction: int) -> _Surface:
        return _Surface(
            *slice_faces_plane(
                self.vertices,
                self.faces,
                (0, direction, 0),
                (0, plane_y, 0),
                uv=self.uv,
            )
        )


def _read_surface(prim: Any) -> _Surface:
    mesh = UsdGeom.Mesh(prim)
    return _Surface(
        np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32),
        np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(
            -1, 3
        ),
        np.asarray(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").Get(), dtype=np.float32),
    )


def _bind(
    vertices: np.ndarray, rest: np.ndarray, candidates: np.ndarray
) -> tuple[np.ndarray, ...]:
    distance, indices = cKDTree(rest[candidates]).query(vertices, k=8)
    ids = candidates[indices].astype(np.int32)
    weights = 1.0 / (distance**2 + 0.005**2)
    weights = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
    offsets = vertices - np.einsum("vk,vkj->vj", weights, rest[ids])
    return ids, weights, offsets.astype(np.float32)


class _LoafSkin:
    def __init__(
        self, demo: Any, asset: _BreadAssets, cut_planes: tuple[float, float]
    ) -> None:
        self.world = demo.world
        rest = demo.rest
        cut_y, second_y = cut_planes
        packed_rest = asset.positions @ asset.pose[:3, :3].T + asset.pose[:3, 3]
        translation = rest[0] - packed_rest[0]
        if not np.allclose(packed_rest + translation, rest, atol=1e-6, rtol=0):
            raise ValueError(
                "The packaged loaf particle ordering differs from the W1 loaf."
            )
        local_first_y = asset.spec["cut_y_m"]
        if not np.isclose(local_first_y + translation[1], cut_y, atol=1e-6, rtol=0):
            raise ValueError("The packaged cut plane does not match W1's first target.")

        prims = {
            name: asset.stage.GetPrimAtPath(path)
            for name, path in asset.spec["shell_prims"].items()
        }
        surfaces = {name: _read_surface(prim) for name, prim in prims.items()}
        with np.load(asset.path("skin_bindings"), allow_pickle=False) as data:
            bindings = {
                name: tuple(
                    data[f"{name}_{field}"]
                    for field in ("particle_ids", "weights", "rest_offsets")
                )
                for name in surfaces
            }
        surfaces = {name: mesh.shifted(translation) for name, mesh in surfaces.items()}

        # The second plane splits the published first-cut remainder. Duplicate
        # the authored crumb faces at the symmetric plane with their UVs and
        # opposite windings intact.
        second_offset = np.array((0, second_y - cut_y, 0))
        middle = np.flatnonzero((rest[:, 1] > cut_y) & (rest[:, 1] < second_y))
        end = np.flatnonzero(rest[:, 1] > second_y)
        second_patches = {
            "middle_crust": (surfaces["loaf_crust"].clipped(second_y, -1), middle),
            "end_crust": (surfaces["loaf_crust"].clipped(second_y, 1), end),
            "middle_second_crumb": (
                surfaces["slice_crumb"].shifted(second_offset),
                middle,
            ),
            "end_crumb": (surfaces["loaf_crumb"].shifted(second_offset), end),
        }
        for name, (mesh, candidates) in second_patches.items():
            surfaces[name] = mesh
            bindings[name] = _bind(mesh.vertices, rest, candidates)

        self.names = tuple(surfaces)
        self.ids = list(range(len(self.names)))
        for layer, source in (("crust", "intact_crust"), ("crumb", "loaf_crumb")):
            config = _preview_material(prims[source], "w1_bread_" + layer)
            material = self.world.get_env().create_pbr_material(config.uid).get_inst()
            material.set_pbr_param("baseColor", *config.base_color[:3])
            material.set_pbr_param("metallic", config.metallic)
            material.set_pbr_param("roughness", config.roughness)
            material.set_base_color_map(config.base_color_texture)
            material_id = material.get_material_id()
            names = [name for name in self.names if name.endswith(layer)]
            arrays = [[], [], [], [], [], []]
            for name in names:
                vertices, faces, uv = surfaces[name]
                ids, weights, offsets = bindings[name]
                for group, values, dtype in zip(
                    arrays,
                    (faces, vertices, uv, ids, weights, offsets),
                    (
                        np.int32,
                        np.float32,
                        np.float32,
                        np.int32,
                        np.float32,
                        np.float32,
                    ),
                    strict=True,
                ):
                    group.append(
                        torch.as_tensor(
                            np.require(values, dtype=dtype, requirements=["C", "W"]),
                            device=demo.args.device,
                        )
                    )
            faces, vertices, uv, ids, weights, offsets = arrays
            result = self.world.register_soft_meshes_to_renderer(
                [self.names.index(name) for name in names],
                material_id,
                material_id,
                faces,
                vertices,
                uv,
                ids,
                weights,
                visible_flags=[name in _PHASES[0] for name in names],
                rest_offsets_list=offsets,
            )
            if any(value < 0 for value in result):
                raise RuntimeError(f"Bread {layer} mesh registration failed: {result}")

    def publish(self, demo: Any) -> None:
        phase = max(demo.observed_piece_counts, default=1) - 1
        visible = [name in _PHASES[phase] for name in self.names]
        points = wp.to_torch(demo.bread.get_particle_positions()).contiguous()
        result = self.world.sync_soft_meshes_to_renderer(
            self.ids, points, visible_flags=visible, update_flags=visible
        )
        if any(value < 0 for value in result):
            raise RuntimeError(f"Bread mesh publication failed: {result}")


def with_bread_skin(example: type) -> type:
    """Keep the W1 expert and material physics with its packaged loaf visuals."""
    from demo_dexuni_mjmpm_w1_bread_three_pieces import CUT_Y, SECOND_CUT_Y

    class WithPackagedBread(example):
        def __init__(self, world: Any, args: Any) -> None:
            self.loaf_asset = _BreadAssets()
            super().__init__(world, args)
            try:
                self.loaf_skin = _LoafSkin(self, self.loaf_asset, (CUT_Y, SECOND_CUT_Y))
                cohesive = self.cut.cohesion
                history = (
                    self.cut.damage,
                    cohesive.active,
                    cohesive.lengths,
                    cohesive.previous_tool,
                    *(array for pair in self.cut.materials for array in pair),
                )
                self.initial_history = tuple(
                    (array, wp.clone(array)) for array in history
                )
            except BaseException:
                self.scene.close()
                raise

        def build_task(self, builder: Any) -> None:
            super().build_task(builder)
            bread = next(item for item in builder.particle_sets if item.name == "bread")
            bread.render_radius = 0.00001
            board = (
                self.loaf_asset.stage.GetDefaultPrim()
                .GetChild("Environment")
                .GetChild("board")
            )
            config = _preview_material(board, "chopping_board_material")
            builder.materials[config.uid] = dexsim.spawn.MaterialDesc(
                name=config.uid,
                base_color=tuple(config.base_color),
                base_color_map=config.base_color_texture,
                metallic=config.metallic,
                roughness=config.roughness,
            )

        def publish_bread_skin(self) -> None:
            self.loaf_skin.publish(self)

        def restore_bread_history(self) -> None:
            """Restore cohesion and damage buffers in place after the scene reset."""
            for live, initial in self.initial_history:
                wp.copy(live, initial)
            wp.synchronize_device(self.args.device)

    return WithPackagedBread
