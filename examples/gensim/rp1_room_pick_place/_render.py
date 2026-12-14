# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Render contact-executed RP1 trajectories, without stepping physics during replay."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
import mujoco
import numpy as np
from PIL import Image, ImageEnhance
import torch
from scipy.ndimage import gaussian_filter1d
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    DLSSCfg,
    DenoisingCfg,
    RenderCfg,
    UsdImportCfg,
    UsdSourceCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.sim.shapes import MeshCfg, CubeCfg
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.visualization import VisualizationCfg
from ._lighting import add_lighting

FPS = 24


def pose(x, rot):
    p = np.eye(4, dtype=np.float32)
    p[:3, :3] = rot.reshape(3, 3)
    p[:3, 3] = x
    return p


def visuals(sim, m):
    base = m.body("base_link").id
    branch = set()
    for b in range(1, m.nbody):
        up = b
        while up > 0 and up != base:
            up = m.body_parentid[up]
        if up == base:
            branch.add(b)
    objects = []
    for g in range(m.ngeom):
        name = m.geom(g).name
        if name in (
            "l_gripper_base",
            "r_gripper_base",
            "l_pad_plus",
            "l_pad_minus",
            "r_pad_plus",
            "r_pad_minus",
        ):
            shade = VisualMaterialCfg(
                base_color=[0.18, 0.26, 0.32, 1.0], roughness=0.56, metallic=0.10
            )
            obj = sim.add_visual_object(
                VisualObjectCfg(
                    uid=name,
                    shape=CubeCfg(size=2 * m.geom_size[g], visual_material=shade),
                )
            )
            objects.append((obj, g))
            continue
        if (
            m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
            or m.geom_bodyid[g] not in branch
            or m.geom_contype[g] != 0
        ):
            continue
        mesh = m.geom_dataid[g]
        v = m.mesh_vertadr[mesh]
        f = m.mesh_faceadr[mesh]
        rgb = (
            m.mat_rgba[m.geom_matid[g]].copy()
            if m.geom_matid[g] >= 0
            else m.geom_rgba[g].copy()
        )
        if rgb[3] <= 0.2:
            rgb[3] = 1.0
        material = VisualMaterialCfg(
            base_color=rgb.tolist(), roughness=0.56, metallic=0.07
        )
        model = sim.add_visual_object(
            VisualObjectCfg(
                uid=f"rp1_visual_{g}",
                shape=MeshCfg(
                    vertices=m.mesh_vert[v : v + m.mesh_vertnum[mesh]].copy(),
                    triangles=m.mesh_face[f : f + m.mesh_facenum[mesh]].copy(),
                    visual_material=material,
                ),
            )
        )
        objects.append((model, g))
    if len(objects) != 35:
        raise ValueError(
            f"Expected 29 RP1 visual parts and six H1 gripper parts, got {len(objects)}"
        )
    return objects


def render(
    run: Path,
    layout: dict,
    visual_root: Path,
    dest: Path,
    width: int,
    height: int,
    sample: list[int] | None = None,
):
    summary = json.loads((run / "task.json").read_text())
    if not summary["complete_task"]:
        raise ValueError(f"The rollout did not complete the task: {run}")
    m = mujoco.MjModel.from_xml_path(str(run / "scene.xml"))
    d = mujoco.MjData(m)
    rows = np.load(run / "trace.npz", allow_pickle=False)["state"][:, : m.nq]
    root_xy = gaussian_filter1d(rows[:, :2], 5, axis=0, mode="nearest")
    phases = {name: int(i) for i, name in summary["phases"]}
    cfg = RenderCfg(
        renderer="rt",
        spp=12,
        min_bounces=4,
        max_bounces=10,
        denoising=DenoisingCfg(window="off", offscreen="dlss"),
        dlss=DLSSCfg(
            dlss_quality=5, frame_time_delta_ms=1000.0 / FPS, tiled_enabled=False
        ),
        tone_mapping_enabled=True,
        tone_mapping_type="aces",
        tone_mapping_exposure=0.50,
    )
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            visualization=VisualizationCfg(backend="none"),
            width=width,
            height=height,
            device="cpu",
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            render_cfg=cfg,
        )
    )
    try:
        room = sim.add_usd(
            UsdImportCfg(
                name="room",
                source=UsdSourceCfg(
                    file_path=str(visual_root / layout["source_scene"])
                ),
            )
        )
        sim.add_visual_object(
            VisualObjectCfg(
                uid="Kitchen interior return wall",
                init_pos=(-0.23, 5.24, 1.4),
                shape=CubeCfg(
                    size=[0.13, 1.78, 2.8],
                    visual_material=VisualMaterialCfg(
                        base_color=[0.82, 0.79, 0.72, 1.0], roughness=0.81
                    ),
                ),
            )
        )
        add_lighting(sim, 1.0, rear_area=False)
        robot = visuals(sim, m)
        donors = []
        for role, label in [("target", "object"), ("container", "receptacle")]:
            raw = layout["custom_objects"][role]
            diff = np.eye(4)
            diff[:3, 3] = -np.array(raw["visual_origin_m"])
            pack = (visual_root / raw["stage"]).resolve()
            result = sim.add_usd(
                UsdImportCfg(
                    name=label,
                    namespace=label,
                    source=UsdSourceCfg(file_path=str(pack)),
                    pose=diff,
                )
            )
            donors.extend((obj, m.body(label).id) for obj in result.values())
        camera = sim.add_sensor(
            CameraCfg(
                uid="rp1_room_camera",
                width=width,
                height=height,
                near=0.025,
                far=25.0,
                intrinsics=(0.615 * width, 0.615 * width, width / 2, height / 2),
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(1.91, 1.20, 1.43), target=(0.475, 2.57, 0.765)
                ),
            )
        )
        sim.prepare()
        sim.enable_physics(False)
        for uid, obj in room.items():
            if (
                room.resource_source_paths[uid].split("/")[2]
                in layout["cleared_visual_prim_names"]
            ):
                obj.set_visible(False)
        bind = [
            (obj, b, obj.get_local_pose(to_matrix=True)[0].cpu().numpy())
            for obj, b in donors
        ]
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_name("." + dest.name)
        command = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-movflags",
            "+faststart",
            str(temp),
        ]
        current = ""
        if sample is None:
            indices = []
            i = 0.0
            while i < len(rows):
                indices.append(min(round(i), len(rows) - 1))
                moving = (
                    phases.get("retreat", len(rows))
                    <= i
                    < phases.get("lower", len(rows))
                )
                i += 50 / FPS * (1.65 if moving else 1.0)
            indices.extend([len(rows) - 1] * FPS)
        else:
            indices = [min(i, len(rows) - 1) for i in sample]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
            try:
                for i in indices:
                    d.qpos[:] = rows[i]
                    mujoco.mj_kinematics(m, d)
                    for obj, g in robot:
                        obj.set_local_pose(
                            torch.as_tensor(
                                pose(d.geom_xpos[g], d.geom_xmat[g])[None],
                                device=obj.device,
                            )
                        )
                    for obj, b, local in bind:
                        p = pose(d.xpos[b], d.xmat[b]) @ local
                        obj.set_local_pose(torch.as_tensor(p[None], device=obj.device))
                    if i >= phases.get("lower", len(rows)):
                        x, y, _ = d.body("receptacle").xpos
                        tag, eye, aim = (
                            "place",
                            (x + 0.70, y + 0.91, 1.22),
                            (x + 0.03, y + 0.17, 0.64),
                        )
                    elif i >= phases.get("retreat", len(rows)) + 29:
                        x, y = root_xy[i]
                        tag, eye, aim = (
                            "carry",
                            (min(1.60, x + 0.88), y - 1.42, 1.59),
                            (x * 0.82, y - 0.02, 0.84),
                        )
                    elif i >= phases.get("lift", len(rows)):
                        tag, eye, aim = (
                            "grasp",
                            (1.49, 2.08, 1.42),
                            (0.455, 2.68, 0.930),
                        )
                    else:
                        tag, eye, aim = "pick", (1.91, 1.20, 1.43), (0.475, 2.57, 0.765)
                    camera.look_at(
                        torch.tensor([eye], device=camera.device, dtype=torch.float32),
                        torch.tensor([aim], device=camera.device, dtype=torch.float32),
                    )
                    for _ in range(6 if tag != current else 1):
                        sim.render_camera_group([camera.group_id])
                        camera.update(fetch_only=True)
                    current = tag
                    rgb = camera.get_data()["color"][0, ..., :3].cpu().numpy()
                    im = ImageEnhance.Color(Image.fromarray(rgb)).enhance(0.83)
                    assert enc.stdin is not None
                    enc.stdin.write(im.tobytes())
            finally:
                enc.stdin.close()
            if enc.wait() != 0:
                raise RuntimeError("ffmpeg encoding failed")
        temp.replace(dest)
        print(dest, len(indices), flush=True)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()
