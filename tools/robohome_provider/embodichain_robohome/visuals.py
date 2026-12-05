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

"""Blender-side export of local-frame render meshes and measurement GLBs."""

from __future__ import annotations
import json
from pathlib import Path
import re
import sys

import bpy
from mathutils import Matrix, Vector


def main() -> None:
    root = Path(sys.argv[-1])
    spec = json.loads((root / "conversion.json").read_text())
    dst = root / "candidate/meshes"
    dst.mkdir()
    origin = Vector(spec["origin"])
    entities = {x["entity_id"]: x for x in spec["entities"]}
    groups = {}
    rows = []
    meshes = [
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH"
        and not any(c.name == "99_Collision_Proxies" for c in o.users_collection)
    ]
    for obj in meshes:
        owner = obj
        while owner and owner.get("entity_id") not in entities:
            owner = owner.parent
        uid = owner["entity_id"] if owner else "home_shell"
        groups.setdefault(uid, []).append(obj)
    if set(entities) - groups.keys():
        raise ValueError(
            f"Missing visual geometry for {sorted(set(entities)-groups.keys())}"
        )
    transforms = {o: o.matrix_world.copy() for o in meshes}
    for obj in meshes:
        obj.parent = None
        obj.matrix_world = transforms[obj]
    tasks = {}
    for item in spec["task_assets"]:
        uid = item["uid"]
        if uid in groups or not all(v > 0 for v in item["size_m"]):
            raise ValueError(f"Invalid task asset {uid}")
        if "mesh" in item:
            bpy.ops.import_scene.gltf(filepath=item["mesh"])
            parts = [o for o in bpy.context.selected_objects if o.type == "MESH"]
            if not parts:
                raise ValueError(f"Empty GLB for {uid}")
            world = {o: o.matrix_world.copy() for o in parts}
            for o in parts:
                o.parent = None
                o.matrix_world = world[o]
            groups[uid] = parts
            tasks[uid] = item
            continue
        bpy.ops.mesh.primitive_cube_add(size=1)
        obj = bpy.context.object
        obj.name = uid
        obj.dimensions = item["size_m"]
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        mat = bpy.data.materials.new(uid)
        mat.diffuse_color = (*item.get("color", [0.65, 0.65, 0.65]), 1)
        mat.use_nodes = True
        mat.node_tree.nodes.get("Principled BSDF").inputs[
            "Base Color"
        ].default_value = mat.diffuse_color
        obj.data.materials.append(mat)
        groups[uid] = [obj]
        tasks[uid] = item
    for uid, objects in sorted(groups.items()):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", uid):
            raise ValueError(f"Unsupported non-USD object identifier {uid!r}")
        bpy.ops.object.select_all(action="DESELECT")
        task = tasks.get(uid)
        pivot = origin if uid == "home_shell" else Vector((0, 0, 0))
        if uid in entities:
            points = [o.matrix_world @ Vector(v) for o in objects for v in o.bound_box]
            pivot = Vector(
                [
                    (min(p[i] for p in points) + max(p[i] for p in points)) / 2
                    for i in range(3)
                ]
            )
        for obj in objects:
            obj.hide_set(False)
            obj.hide_viewport = False
            obj.matrix_world = Matrix.Translation(-pivot) @ obj.matrix_world
            obj.modifiers.new("Triangulate for native import", "TRIANGULATE")
            obj.select_set(True)
        bpy.context.view_layer.update()
        bpy.ops.wm.usd_export(
            filepath=str(dst / f"{uid}.usdc"),
            root_prim_path="/Visual",
            selected_objects_only=True,
            export_cameras=False,
            export_lights=False,
            export_textures_mode="NEW",
        )
        bpy.ops.export_scene.gltf(
            filepath=str(dst / f"{uid}.glb"), export_format="GLB", use_selection=True
        )
        rows.append(
            dict(
                uid=uid,
                position=task["position_m"] if task else list(pivot - origin),
                source_pivot=list(pivot),
                category=(
                    task["category"]
                    if task
                    else entities.get(uid, {}).get("category", "architecture")
                ),
                task=task,
            )
        )
    (root / "objects.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
