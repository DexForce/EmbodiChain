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

"""Read render geometry and poses from a live MicroDuck scene."""

from __future__ import annotations

import mujoco
import numpy as np

__all__: list[str] = []


class SceneGeometry:
    """Project measured bodies into the same geometry for live and recorded views."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        (root,) = (
            i
            for i in range(1, self.model.nbody)
            if self.model.body(i).name.rsplit("/", 1)[-1] == "trunk_base"
        )
        actors = {root}
        for i, parent in enumerate(self.model.body_parentid):
            if parent in actors:
                actors.add(i)
        self.root = root
        self.geoms: list[int] = []
        self.parts: list[dict] = []
        self.meshes: dict[str, np.ndarray] = {}
        for i in range(self.model.ngeom):
            self._register_geom(i, actors)

    def _register_geom(self, index: int, actors: set[int]) -> None:
        m = self.model
        kind = mujoco.mjtGeom(m.geom_type[index]).name.removeprefix("mjGEOM_").lower()
        body_id = int(m.geom_bodyid[index])
        actor = body_id in actors
        group = int(m.geom_group[index])
        if kind == "plane" or group > 2 or (actor and group != 2):
            return
        geom = m.geom(index)
        body = m.body(body_id).name
        # The source model can use an unused world collision-only marker.
        if geom.rgba[3] <= 0:
            return
        mid = int(m.geom_matid[index])
        material = m.material(mid) if mid >= 0 else None
        name = geom.name or (
            m.mesh(int(geom.dataid[0])).name if kind == "mesh" else body
        )
        row = {
            "name": name,
            "body": body,
            "actor": actor,
            "type": kind,
            "size": geom.size.tolist(),
            "color": (material.rgba if material is not None else geom.rgba).tolist(),
            "material": material.name if material is not None else "",
        }
        if kind == "mesh":
            mesh_id = int(geom.dataid[0])
            key = f"mesh_{mesh_id}"
            texture = -1
            if material is not None and body.startswith("ball/"):
                rgb_role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
                texture = int(m.mat_texid[mid, rgb_role])
            if key + "_vertices" not in self.meshes:
                self._register_mesh(mesh_id, key, texture)
            row["mesh"] = key
            if texture >= 0:
                row["texture"] = f"texture_{texture}"
        self.geoms.append(index)
        self.parts.append(row)

    def _register_mesh(self, mesh_id: int, key: str, texture: int) -> None:
        m = self.model
        mesh = m.mesh(mesh_id)
        vertex_start, face_start = int(mesh.vertadr[0]), int(mesh.faceadr[0])
        vertices = m.mesh_vert[vertex_start : vertex_start + int(mesh.vertnum[0])]
        faces = m.mesh_face[face_start : face_start + int(mesh.facenum[0])]
        if texture >= 0 and int(m.mesh_texcoordadr[mesh_id]) >= 0:
            # The compiled OBJ has a separate UV index for each triangle corner.
            indices = m.mesh_facetexcoord[face_start : face_start + len(faces)]
            uv_start = int(m.mesh_texcoordadr[mesh_id])
            uv = m.mesh_texcoord[uv_start + indices].reshape(-1, 2)
            normal = vertices[faces].reshape(-1, 3)
            vertices = normal
            normal = normal / np.maximum(
                np.linalg.norm(normal, axis=1, keepdims=True), 1e-7
            )
            faces = np.arange(vertices.shape[0], dtype=np.int32).reshape(-1, 3)
            self.meshes[key + "_uv"] = uv
            self.meshes[key + "_normals"] = normal
            start = int(m.tex_adr[texture])
            height, width, channels = (
                int(m.tex_height[texture]),
                int(m.tex_width[texture]),
                int(m.tex_nchannel[texture]),
            )
            self.meshes[f"texture_{texture}"] = m.tex_data[
                start : start + height * width * channels
            ].reshape(height, width, channels)
        self.meshes[key + "_vertices"] = vertices
        self.meshes[key + "_faces"] = faces

    def poses(self) -> np.ndarray:
        """Capture one frame in the source model's world coordinate system."""
        pose = np.broadcast_to(
            np.eye(4, dtype=np.float32), (len(self.geoms), 4, 4)
        ).copy()
        pose[:, :3, :3] = self.data.geom_xmat[self.geoms].reshape(-1, 3, 3)
        pose[:, :3, 3] = self.data.geom_xpos[self.geoms]
        return pose
