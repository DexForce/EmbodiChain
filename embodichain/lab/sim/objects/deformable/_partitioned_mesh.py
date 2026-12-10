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
"""One skinned USD surface with patches selected by material connectivity."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from pxr import Usd, UsdGeom, UsdShade
from scipy.spatial import cKDTree
import torch
from trimesh.intersections import slice_faces_plane
import warp as wp

from embodichain.data import get_data_path
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.spawn.descriptors import _pose_from_cfg

__all__: list[str] = []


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

    def clipped(self, axis: int, position: float, direction: int) -> _Surface:
        normal, origin = np.zeros(3), np.zeros(3)
        normal[axis], origin[axis] = direction, position
        return _Surface(
            *slice_faces_plane(
                self.vertices,
                self.faces,
                normal,
                origin,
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


class _PartitionedMesh:
    def __init__(self, sim, asset, index: int, options: Mapping, first_id: int) -> None:
        required = {"usd", "bindings", "patches", "visible_by_count"}
        if (
            not isinstance(options, Mapping)
            or not required <= set(options)
            or set(options) - required - {"derived"}
        ):
            raise ValueError(
                "Partitioned meshes require USD, bindings, patches and visibility groups."
            )
        self.world = sim.spawn_result.world
        self.asset = asset
        self.index = index
        self.cut = sim._material_point_cuts[asset.uid][index]
        stage = Usd.Stage.Open(get_data_path(options["usd"]))
        if (
            UsdGeom.GetStageMetersPerUnit(stage) != 1
            or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z
        ):
            raise ValueError("Partitioned particle meshes must use metres and Z-up.")
        rest = self.cut.rest
        prims = {
            name: stage.GetPrimAtPath(path) for name, path in options["patches"].items()
        }
        surfaces = {name: _read_surface(prim) for name, prim in prims.items()}
        with np.load(get_data_path(options["bindings"]), allow_pickle=False) as data:
            bindings = {
                name: tuple(
                    data[f"{name}_{field}"]
                    for field in ("particle_ids", "weights", "rest_offsets")
                )
                for name in surfaces
            }
        for name, (ids, weights, offsets) in bindings.items():
            if (
                len(ids) != len(surfaces[name].vertices)
                or ids.shape != weights.shape
                or ids.min() < 0
                or ids.max() >= len(rest)
                or not np.allclose(
                    surfaces[name].vertices,
                    offsets + np.einsum("vk,vkj->vj", weights, rest[ids]),
                    rtol=0,
                    atol=5e-6,
                )
            ):
                raise ValueError(f"Invalid particle binding for mesh patch {name!r}.")
        for name, spec in options.get("derived", {}).items():
            if (
                name in surfaces
                or not {"source", "axis", "select"} <= set(spec)
                or (("clip" in spec) == ("translate" in spec))
            ):
                raise ValueError(f"Invalid derived mesh patch {name!r}.")
            source = spec["source"]
            axis = "xyz".index(spec["axis"])
            lower, upper = spec["select"]
            eligible = (
                rest[:, axis] > lower
                if lower is not None
                else np.ones(len(rest), dtype=bool)
            )
            if upper is not None:
                eligible &= rest[:, axis] < upper
            candidates = np.flatnonzero(eligible)
            if len(candidates) < 8:
                raise ValueError(f"Too few bound particles for mesh patch {name!r}.")
            if "clip" in spec:
                coordinate, side = spec["clip"]
                if side not in (-1, 1):
                    raise ValueError("Mesh clip side must be -1 or 1.")
                surface = surfaces[source].clipped(axis, coordinate, side)
            else:
                shift = np.zeros(3)
                shift[axis] = spec["translate"]
                surface = surfaces[source].shifted(shift)
            surfaces[name] = surface
            bindings[name] = _bind(surface.vertices, rest, candidates)
            prims[name] = prims[source]

        self.names = tuple(surfaces)
        self.ids = list(range(first_id, first_id + len(self.names)))
        self.states = tuple(frozenset(state) for state in options["visible_by_count"])
        if not self.states or any(
            not flags or not flags <= set(self.names) for flags in self.states
        ):
            raise ValueError("Every visibility group must list known mesh patches.")
        groups = {}
        for name, prim in prims.items():
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            groups.setdefault(str(material.GetPath()), []).append(name)
        pose = _pose_from_cfg(asset.cfg)
        rotation = pose[:3, :3].T
        translation = pose[:3, 3] + sim.arena_offsets[index].cpu().numpy()
        for i, names in enumerate(groups.values()):
            config = _preview_material(prims[names[0]], f"{asset.uid}_{i}_skin")
            material = sim.create_visual_material(config).mat.get_inst()
            material_id = material.get_material_id()
            arrays = [[] for _ in range(6)]
            for name in names:
                vertices, faces, uv = surfaces[name]
                ids, weights, offsets = bindings[name]
                for group, values, dtype in zip(
                    arrays,
                    (
                        faces,
                        vertices @ rotation + translation,
                        uv,
                        ids,
                        weights,
                        offsets @ rotation,
                    ),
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
                            device=sim.device,
                        )
                    )
            faces, vertices, uv, ids, weights, offsets = arrays
            result = self.world.register_soft_meshes_to_renderer(
                [self.ids[self.names.index(name)] for name in names],
                material_id,
                material_id,
                faces,
                vertices,
                uv,
                ids,
                weights,
                visible_flags=[name in self.states[0] for name in names],
                rest_offsets_list=offsets,
            )
            if any(value < 0 for value in result):
                raise RuntimeError(f"Partitioned mesh registration failed: {result}")

    def publish(self) -> None:
        _, counts = self.cut.components()
        state = self.states[min(len(counts), len(self.states)) - 1]
        visible = [name in state for name in self.names]
        particles = self.asset.data.entities[self.index]
        points = wp.to_torch(particles.get_particle_positions()).contiguous()
        result = self.world.sync_soft_meshes_to_renderer(
            self.ids, points, visible_flags=visible, update_flags=visible
        )
        if any(value < 0 for value in result):
            raise RuntimeError(f"Partitioned mesh publication failed: {result}")
