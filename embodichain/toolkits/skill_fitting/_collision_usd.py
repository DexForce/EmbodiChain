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

"""Author visual surfaces and cached convex pieces as one USD rigid-body asset."""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__: list[str] = []


def _write_compound_usd(
    path: Path, visual_mesh: Path, convex_parts: Path, *, body_type: str
) -> None:
    import trimesh
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    from embodichain.lab.sim.spawn._convex_parts import load_convex_parts

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Body")
    stage.SetDefaultPrim(root.GetPrim())
    rigid = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    # Keep the USD owner enabled so the parser retains the child colliders.
    # The deployment's overlay applies the final static or kinematic actor type.
    rigid.CreateRigidBodyEnabledAttr(True)
    rigid.CreateKinematicEnabledAttr(body_type != "dynamic")

    def mesh_at(name, vertices, triangles):
        mesh = UsdGeom.Mesh.Define(stage, f"/Body/{name}")
        mesh.CreatePointsAttr(np.asarray(vertices, dtype=np.float32).tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
        mesh.CreateFaceVertexIndicesAttr(
            np.asarray(triangles, dtype=int).ravel().tolist()
        )
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        return mesh

    for index, source in enumerate(
        trimesh.load_scene(visual_mesh, process=False).dump()
    ):
        name = f"visual_{index}"
        mesh = mesh_at(name, source.vertices, source.faces)
        mesh.CreateDoubleSidedAttr(True)
        visual = source.visual
        if visual.kind in {"vertex", "face"}:
            colors = (
                visual.vertex_colors if visual.kind == "vertex" else visual.face_colors
            )
            mesh.CreateDisplayColorPrimvar(
                UsdGeom.Tokens.vertex
                if visual.kind == "vertex"
                else UsdGeom.Tokens.uniform
            ).Set([Gf.Vec3f(*row) for row in (colors[:, :3] / 255).tolist()])
        if visual.kind == "texture":
            material = visual.material
            looks = f"/Body/Looks_{index}"
            usd_material = UsdShade.Material.Define(stage, looks)
            surface = UsdShade.Shader.Define(stage, f"{looks}/Surface")
            surface.CreateIdAttr("UsdPreviewSurface")
            color = surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
            factor = getattr(material, "baseColorFactor", None)
            if factor is None:
                factor = getattr(material, "diffuse", None)
            if factor is not None:
                factor = np.asarray(factor, dtype=float)[:3]
                color.Set(
                    Gf.Vec3f(*(factor / 255 if factor.max() > 1 else factor).tolist())
                )
            texture = getattr(material, "baseColorTexture", None)
            if texture is None:
                texture = getattr(material, "image", None)
            if texture is not None and visual.uv is not None:
                png = path.with_name(f"{path.stem}.{name}.png")
                texture.save(png)
                UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
                ).Set(np.asarray(visual.uv, dtype=np.float32).tolist())
                reader = UsdShade.Shader.Define(stage, f"{looks}/UV")
                reader.CreateIdAttr("UsdPrimvarReader_float2")
                reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
                sampler = UsdShade.Shader.Define(stage, f"{looks}/ColorTexture")
                sampler.CreateIdAttr("UsdUVTexture")
                sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                    Sdf.AssetPath(f"./{png.name}")
                )
                sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                    reader.ConnectableAPI(), "result"
                )
                sampler.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                color.ConnectToSource(sampler.ConnectableAPI(), "rgb")
            surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            usd_material.CreateSurfaceOutput().ConnectToSource(
                surface.ConnectableAPI(), "surface"
            )
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(usd_material)

    for index, (vertices, triangles) in enumerate(load_convex_parts(convex_parts)):
        mesh = mesh_at(f"collision_{index}", vertices, triangles)
        mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
            UsdPhysics.Tokens.convexHull
        )
    stage.GetRootLayer().Save()
