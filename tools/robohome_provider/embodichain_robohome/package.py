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

"""Publish real USDZ and local-frame GLB geometry for GenSim rigid scene v1."""

from __future__ import annotations
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

from .collisions import check_fixtures
from .provider import digest, read, write_json


def publish(root: Path) -> None:
    from embodichain.gen_sim.workflow import load_generated_scene

    spec = read(root / "request.json")
    dst = root / "candidate"
    spec_rows = read(root / "objects.json")
    physics = read(root / "sim/sim_manifest.json")
    boxes = {row["uid"]: [] for row in spec_rows}
    semantics = read(dst / "home_semantics.json")
    slab = semantics["floor_slab"]
    # The upstream export pads flat, material-partitioned floor faces on both
    # sides. Use the measured slab height and room extents for the actual floor.
    boxes["home_shell"].extend(
        b for b in physics["arch_colliders"] if b["object"] != slab["object_name"]
    )
    for room in semantics["source_floor_plan"]["rooms"]:
        x0, y0, x1, y1 = room["bounds_m"]
        half_z = slab["thickness_m"] / 2
        boxes["home_shell"].append(
            dict(
                center=[(x0 + x1) / 2, (y0 + y1) / 2, slab["top_z_m"] - half_z],
                half_extents=[(x1 - x0) / 2, (y1 - y0) / 2, half_z],
            )
        )
    for ent in physics["entities"]:
        boxes.get(ent["entity_id"], boxes["home_shell"]).extend(ent["colliders"])
    for door in physics["articulations"]:
        boxes["home_shell"].append(
            dict(
                center=door["leaf_center_xyz_m"],
                half_extents=door["leaf_half_extents_m"],
                yaw_rad=0,
            )
        )
    source = dst / "home.usdc"
    packaged = dst / "scene.usdz"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    home = UsdGeom.Xform.Define(stage, "/Home")
    stage.SetDefaultPrim(home.GetPrim())
    world_colliders = {}
    objects = []
    for row in spec_rows:
        uid = row["uid"]
        path = "/Home/" + uid
        task = row["task"]
        body_type = task["body_type"] if task else "static"
        if body_type not in {"dynamic", "static"}:
            raise ValueError(f"Unsupported body type: {body_type}")
        owner = UsdGeom.Xform.Define(stage, path)
        owner.AddTranslateOp().Set(Gf.Vec3d(*row["position"]))
        prim = owner.GetPrim()
        rigid = UsdPhysics.RigidBodyAPI.Apply(prim)
        rigid.CreateKinematicEnabledAttr(body_type == "static")
        if body_type == "dynamic":
            if task["mass_kg"] <= 0:
                raise ValueError(f"Invalid mass for {uid}")
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(task["mass_kg"])
        stage.DefinePrim(path + "/Visual").GetReferences().AddReference(
            f"./meshes/{uid}.usdc"
        )
        colliders = boxes[uid]
        if task:
            colliders = task.get(
                "colliders",
                [
                    dict(
                        center=row["source_pivot"],
                        half_extents=[x / 2 for x in task["size_m"]],
                    )
                ],
            )
        if not colliders:
            raise ValueError(f"Missing collision geometry for {uid}")
        world_colliders[uid] = []
        material = None
        if task and "contact" in task:
            settings = task["contact"]
            material = UsdShade.Material.Define(stage, f"/Home/PhysicsMaterials/{uid}")
            contact = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            contact.CreateStaticFrictionAttr(settings["static_friction"])
            contact.CreateDynamicFrictionAttr(settings["dynamic_friction"])
            contact.CreateRestitutionAttr(0.0)
        for i, box in enumerate(colliders):
            cube = UsdGeom.Cube.Define(stage, f"{path}/collision_{i}")
            cube.CreateSizeAttr(1)
            cube.CreateVisibilityAttr("invisible")
            center = [
                a - b for a, b in zip(box["center"], row["source_pivot"], strict=True)
            ]
            world_colliders[uid].append(
                {
                    **box,
                    "center": [
                        a + b for a, b in zip(center, row["position"], strict=True)
                    ],
                }
            )
            cube.AddTranslateOp().Set(Gf.Vec3d(*center))
            if box.get("yaw_rad"):
                cube.AddRotateZOp().Set(math.degrees(box["yaw_rad"]))
            cube.AddScaleOp().Set(
                Gf.Vec3f(*(max(0.0001, 2 * h) for h in box["half_extents"]))
            )
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            if material:
                UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
                    material, materialPurpose="physics"
                )
                cube.GetPrim().CreateAttribute(
                    "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
                ).Set(settings["contact_offset_m"])
                cube.GetPrim().CreateAttribute(
                    "physxCollision:restOffset", Sdf.ValueTypeNames.Float
                ).Set(0.0)
        glb = f"meshes/{uid}.glb"
        objects.append(
            dict(
                uid=uid,
                kind="rigid",
                name=uid,
                description=(task or {}).get("description", row["category"]),
                category=row["category"],
                source_prim_path=path,
                mesh_path=glb,
                mesh_sha256=digest(dst / glb),
                physics={
                    "body_type": "kinematic" if body_type == "static" else body_type,
                    **(
                        {"attrs": {"mass_props": {"mass": task["mass_kg"]}}}
                        if body_type == "dynamic"
                        else {}
                    ),
                },
                pose=dict(
                    position=row["position"],
                    rotation_euler_xyz_degrees=[0, 0, 0],
                    scale=[1, 1, 1],
                ),
            )
        )
    check_fixtures(world_colliders, {r["uid"] for r in spec_rows if r["task"]})
    semantics = read(dst / "home_semantics.json")
    semantics.update(
        fixture_collision_check="passed",
        door_representation="fixed at saved pose",
        entities=[
            {"uid": o["uid"], "prim": o["source_prim_path"], "category": o["category"]}
            for o in objects
        ],
    )
    write_json(dst / "home_semantics.json", semantics)
    stage.GetRootLayer().Save()
    if UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(source)))[2]:
        raise ValueError("Unresolved visual dependencies")
    # Resolve authored USD composition now. The native singleton reader
    # expects packaged visuals to be actual mesh prims.
    flat = root / "flattened.usdc"
    stage.Flatten().Export(str(flat))
    if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(flat)), str(packaged)):
        raise ValueError("USDZ packaging failed")
    reopened = Usd.Stage.Open(str(packaged))
    packaged_layers, packaged_assets, missing = UsdUtils.ComputeAllDependencies(
        Sdf.AssetPath(str(packaged))
    )
    referenced = [layer.realPath for layer in packaged_layers] + list(packaged_assets)
    if missing or any(
        not (p == str(packaged) or p.startswith(str(packaged) + "["))
        for p in referenced
    ):
        raise ValueError("USDZ references files outside its package")
    for row in spec_rows:
        if row["task"] and row["task"]["body_type"] == "dynamic":
            prim = reopened.GetPrimAtPath("/Home/" + row["uid"])
            if not math.isclose(
                UsdPhysics.MassAPI(prim).GetMassAttr().Get(),
                row["task"]["mass_kg"],
                rel_tol=1e-6,
            ):
                raise ValueError(f"USD mass readback failed for {row['uid']}")
    if not all(
        reopened.GetPrimAtPath(o["source_prim_path"]).HasAPI(UsdPhysics.RigidBodyAPI)
        for o in objects
    ):
        raise ValueError("USDZ rigid prim readback failed")
    inventory = {
        str(f.relative_to(dst)): digest(f)
        for f in sorted(dst.rglob("*"))
        if f.is_file()
    }
    write_json(
        dst / "generated_scene.json",
        dict(
            schema_version="embodichain.generated-scene/v1",
            scene_id=root.name,
            source={
                "image_sha256": spec["image_sha256"],
                "provider": "robohome",
                "request_hash": spec["request_hash"],
            },
            requirements_sha256=spec["requirements_sha256"],
            coordinates=dict(editable_frame="Y-up", runtime_frame="Z-up", units="m"),
            runtime_asset=dict(path=packaged.name, sha256=inventory[packaged.name]),
            objects=objects,
            graph=dict(
                nodes=[dict(object_id=o["uid"], parent_id=None) for o in objects],
                relations=[],
            ),
            artifacts=inventory,
        ),
    )
    load_generated_scene(dst)
