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

"""Render the host side of the Alloy comparisons with DexSim OfflineRT."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import dexsim
import numpy as np
from dexsim.spawn import CameraDesc, GeometryDesc, LightDesc, MaterialDesc
from PIL import Image
from scipy.spatial.transform import Rotation
from render_official import VIEWS, gate_look


def transform(pose: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def world_config() -> dexsim.WorldConfig:
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    cfg = dexsim.WorldConfig()
    cfg.open_windows = False
    cfg.init_ground = False
    cfg.use_default_physics = False
    cfg.backend = dexsim.types.Backend.OPENGL
    cfg.renderer = dexsim.types.Renderer.OFFLINERT
    cfg.raytrace_config.spp = 32
    cfg.raytrace_config.render_iterations_per_frame = 1
    mode = dexsim.types.RTRenderMode.OPTIX_DENOISE
    cfg.set_rt_render_modes(window=mode, offscreen=mode)
    return cfg


def finish(
    name: str, rgb: tuple, roughness: float = 0.55, metallic: float = 0.0, **kw: Any
) -> MaterialDesc:
    return MaterialDesc(
        name=name,
        base_color=(*rgb, 1.0),
        color_space="linear",
        roughness=roughness,
        metallic=metallic,
        double_sided=True,
        **kw,
    )


def material(key: str) -> MaterialDesc:
    # DexSim PBR and Alloy AgX use different transfer functions: these are
    # renderer-side fits to the reference swatches, not physics materials.
    if key == "towel_linen":
        return finish(key, (0.72, 0.33, 0.29), 0.90)
    if key == "water":
        return finish(key, (0.92, 0.97, 1.0), 0.015, ior=1.333, transmission=0.97)
    if key == "ball_finish":
        return finish(key, (0.82, 0.63, 0.25), 0.22, 0.88)
    if key == "finger_pad":
        return finish(key, (0.032, 0.036, 0.04), 0.60)
    if key == "palm_metal":
        return finish(key, (0.20, 0.22, 0.24), 0.36, 0.94)
    if key == "table_top":
        return finish(key, (0.30, 0.33, 0.36), 0.55)
    if key == "block_finish":
        return finish(key, (0.73, 0.31, 0.16), 0.38)
    if key == "cup_glaze":
        return finish(key, (0.86, 0.84, 0.80), 0.35)
    if key == "floor":
        return finish("floor", (0.72, 0.72, 0.70), 0.78)
    raise ValueError(f"Unknown review material: {key}")


def native_material(world: dexsim.World, key: str) -> Any:
    desc = material(key)
    template = world.get_env().create_pbr_material("review_" + key)
    inst = template.get_inst()
    inst.set_pbr_param("baseColor", *desc.base_color[:3])
    inst.set_pbr_param("roughness", desc.roughness)
    inst.set_pbr_param("metallic", desc.metallic)
    if key == "water":
        inst.update_pbr_material_type("BSDF_GGX_SMITH")
        inst.set_pbr_param("colorAbsorption", 0.005, 0.005, 0.005)
        inst.set_pbr_param("scaleAbsorption", 0.01)
        inst.set_pbr_param("ior", desc.ior)
        inst.set_pbr_param("transmission", desc.transmission)
        inst.set_pbr_param("volume_thickness", 0.055)
        inst.set_pbr_param("volume_attenuation_distance", 0.65)
        inst.set_pbr_param("volume_attenuation_color", 0.82, 0.94, 1.0)
    return inst


def rigid_geometry(sim: Any) -> tuple:
    """Read render-neutral triangle meshes, local transforms and body ownership."""
    from alloy.camera.from_newton import scene_from_model

    poses = sim.engine.state.body_q.numpy() if sim.engine.model.body_count else []
    return scene_from_model(sim.engine.model), list(sim.engine.model.body_label), poses


class ReviewCamera:
    """Native camera and visual-only rigid meshes copied from the reference geometry."""

    def __init__(
        self, builder, geometry, case, checkout, width=640, height=400, skip_body=None
    ):

        self.width, self.height = width, height
        self.eye, self.target, fov = VIEWS[case]
        look = gate_look(checkout, case)
        sd, body_labels, body_pose = geometry
        materials = {}
        self.links = []
        self.handles = []
        for i, (mi, bi, local, label) in enumerate(
            zip(sd.inst_mesh, sd.inst_body, sd.inst_local, sd.inst_name)
        ):
            if skip_body is not None and bi == skip_body:
                continue
            mesh = sd.meshes[mi]
            name = f"review_shape_{i}"
            ref_names = [label, body_labels[bi] if bi >= 0 else ""]
            key = next(
                (
                    rule["material"]
                    for rule in look["assign"]
                    if any(re.search(rule["match"], n) for n in ref_names)
                ),
                "floor",
            )
            if key not in materials:
                materials[key] = native_material(builder.world, key)
            local = transform(local)
            pose = transform(body_pose[bi]) @ local if bi >= 0 else local
            builder.add_mesh(
                name,
                GeometryDesc.mesh(vertices=mesh.points, triangles=mesh.tris),
                material=materials[key],
                pose=pose,
                per_env=False,
            )
            if bi >= 0:
                self.links.append((name, int(bi), local))
        light = look["lights"][0]
        pose = np.eye(4)
        pose[:3, 3] = light["eye"]
        direction = np.asarray(light["target"]) - pose[:3, 3]
        builder.add_light(
            LightDesc(
                name="review_key",
                pose=pose,
                light_type=dexsim.render.LightType.RECT,
                rect_size=(light["size_m"],) * 2,
                direction=tuple(direction / np.linalg.norm(direction)),
                intensity=110.0,
                color=(1.0, 0.95, 0.88),
            )
        )
        focal = 0.5 * height / np.tan(np.deg2rad(fov) / 2)
        self.intrinsic = np.array(
            [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]]
        )
        builder.add_camera(
            CameraDesc(
                name="review_camera",
                width=width,
                height=height,
                headless=True,
                intrinsic=self.intrinsic,
                near=0.001,
                far=100.0,
            )
        )

    def bind(self, scene: Any) -> None:
        scene.set_environment_light_emission([0.85, 0.89, 0.94])
        scene.set_environment_light_intensity(75.0)
        self.handles = [
            (scene.get_object(name), bi, local) for name, bi, local in self.links
        ]
        self.camera = scene.get_camera("review_camera")
        self.camera.look_at(self.eye, self.target, (0.0, 0.0, 1.0))
        self.camera.open_camera()

    def render(self, body_q: np.ndarray | None) -> np.ndarray:
        for handle, bi, local in self.handles:
            handle.set_local_pose(transform(body_q[bi]) @ local)
        # Resolve the offscreen denoised target at the newly submitted pose.
        self.camera.render()
        self.camera.render()
        return np.asarray(self.camera.get_rgb_map())[..., :3].copy()

    def close(self) -> None:
        self.camera.close_camera()


class ManagerReview:
    """Capture live rigid examples using EmbodiChain's DexSim camera sensor."""

    def __init__(self, sim: Any, case: str, checkout: Path, dest: Path) -> None:
        from embodichain.lab.sim.cfg import LightCfg, VisualObjectCfg
        from embodichain.lab.sim.shapes import CubeCfg
        from embodichain.lab.sim.sensors import CameraCfg

        self.dest = dest / "dexsim-camera"
        self.dest.mkdir(parents=True, exist_ok=True)
        self.sim = sim
        self.case = case
        eye, target, fov = VIEWS[case]
        f = 200.0 / np.tan(np.deg2rad(fov) / 2)
        self.camera = sim.add_sensor(
            CameraCfg(
                uid="review_camera",
                width=640,
                height=400,
                intrinsics=(f, f, 320.0, 200.0),
                extrinsics=CameraCfg.ExtrinsicsCfg(eye=eye, target=target),
            )
        )
        light = gate_look(checkout, case)["lights"][0]
        direction = np.asarray(light["target"]) - light["eye"]
        sim.add_light(
            LightCfg(
                uid="review_key",
                light_type="rect",
                init_pos=light["eye"],
                direction=tuple(direction / np.linalg.norm(direction)),
                rect_width=light["size_m"],
                rect_height=light["size_m"],
                color=(1.0, 0.95, 0.88),
                intensity=110.0,
            )
        )
        self.ground = sim.add_visual_object(
            VisualObjectCfg(
                uid="review_floor",
                shape=CubeCfg(size=(100.0, 100.0, 0.002)),
                init_pos=(0, 0, -0.001),
            )
        )

    def bind(self) -> None:
        from embodichain.lab.sim.material import VisualMaterialCfg

        self.sim.set_ground_plane_visibility(False)
        self.sim.set_emission_light(color=[0.85, 0.89, 0.94], intensity=75.0)

        def mat(key):
            desc = material(key)
            return self.sim.create_visual_material(
                VisualMaterialCfg(
                    uid="review_" + key,
                    base_color=[
                        *(1.055 * np.power(desc.base_color[:3], 1 / 2.4) - 0.055),
                        1.0,
                    ],
                    metallic=desc.metallic,
                    roughness=desc.roughness,
                )
            )

        self.ground.set_visual_material(mat("floor"))
        if self.case == "01_drop_box":
            self.sim.get_rigid_object("box").set_visual_material(mat("block_finish"))
            self.sim.get_rigid_object("table").set_visual_material(mat("table_top"))
        else:
            self.sim.get_rigid_object("cube").set_visual_material(mat("block_finish"))
            hand = self.sim.get_articulation("gripper")
            hand.set_visual_material(
                mat("finger_pad"), link_names=["finger_left", "finger_right"]
            )
            hand.set_visual_material(mat("palm_metal"), link_names=["palm"])

    def capture(self, frame: int) -> None:
        self.sim.render_camera_group([self.camera.group_id])
        self.camera.update(fetch_only=True)
        rgb = self.camera.get_data()["color"][0, ..., :3].cpu().numpy()
        Image.fromarray(rgb).save(self.dest / f"{frame:04d}.png")
