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

"""One frozen DexSim Hybrid Scene, published once to both camera slots per committed state."""

from __future__ import annotations

import sys
import traceback
import xml.etree.ElementTree as ET
from multiprocessing.connection import Listener
from pathlib import Path

import cv2
import dexsim
import numpy as np
from dexsim.spawn import (
    CameraDesc,
    GaussianSplatDesc,
    GeometryDesc,
    LightDesc,
    MaterialDesc,
    SceneBuilder,
)
from scipy.spatial.transform import Rotation

CUP = [
    ("cup_floor", 0, 0, 0, 0.071, 0.071, 0.004),
    ("cup_xp", 0.068, 0, 0.044, 0.003, 0.071, 0.044),
    ("cup_xm", -0.068, 0, 0.044, 0.003, 0.071, 0.044),
    ("cup_yp", 0, 0.068, 0.044, 0.065, 0.003, 0.044),
    ("cup_ym", 0, -0.068, 0.044, 0.065, 0.003, 0.044),
]

OFFSET = np.array([0.5, 0.5, 0.86], np.float32)


def pose(p=(0, 0, 0), rot: np.ndarray | None = None) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[:3, 3] = p
    if rot is not None:
        m[:3, :3] = rot
    return m


def transform(row: np.ndarray) -> np.ndarray:
    return pose(row[:3] + OFFSET, Rotation.from_quat(row[3:]).as_matrix())


def look_at(eye, target) -> np.ndarray:
    eye = np.array(eye)
    f = np.array(target) - eye
    f = f / np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1])
    x = x / np.linalg.norm(x)
    return pose(eye, np.stack([x, np.cross(x, f), -f], axis=1))


def local_origin(node: ET.Element | None) -> np.ndarray:
    if node is None:
        return np.eye(4, dtype=np.float32)
    return pose(
        np.fromstring(node.get("xyz", "0 0 0"), sep=" "),
        Rotation.from_euler(
            "xyz", np.fromstring(node.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix(),
    )


class CommonScene:
    def __init__(self, out: Path, office_ply: Path, robot_urdf: Path):
        out.mkdir(exist_ok=True, parents=True)
        self.out = out
        cfg = dexsim.WorldConfig()
        cfg.gpu_id = 0
        cfg.open_windows = cfg.init_ground = cfg.show_axis = False
        cfg.backend = dexsim.types.Backend.VULKAN
        cfg.renderer = dexsim.types.Renderer.HYBRID
        cfg.use_default_physics = False
        cfg.gaussian_config.enabled = True
        cfg.gaussian_config.approach = dexsim.GaussianRenderApproach.RASTER_CUDA
        cfg.raytrace_config.output_srgb = False
        self.world = dexsim.World(cfg)
        self.world.set_manual_update(True)
        self.world.enable_physics(False)
        b = SceneBuilder(self.world)
        b.add_gaussian_splat(
            GaussianSplatDesc(
                "office_scan",
                str(office_ply),
                pose=pose(rot=Rotation.from_euler("x", 90, degrees=True).as_matrix()),
            )
        )
        urdf = robot_urdf
        xml = ET.parse(urdf)
        names = ["fr3_link" + str(i) for i in range(8)] + [
            "fr3_hand",
            "fr3_leftfinger",
            "fr3_rightfinger",
        ]
        for name in names:
            v = xml.find(f'.//link[@name="{name}"]/visual')
            path = (
                urdf.parents[1]
                / v.find("geometry/mesh")
                .get("filename")
                .split("package://franka_emika_panda/")[1]
            )
            mesh = GeometryDesc.mesh(
                file_path=str(path), local_transform=local_origin(v.find("origin"))
            )
            b.add_mesh(name, mesh, physics=None, per_env=False)
        self.hand_fixed = pose(
            [0, 0, 0.107], Rotation.from_euler("z", -np.pi / 4).as_matrix()
        )
        neutral = MaterialDesc(
            "platform_grey", base_color=(0.41, 0.46, 0.49, 1.0), roughness=0.75
        )
        # Visual dimensions of the receiving cup in metres.

        self.cup = CUP
        mint = MaterialDesc(
            "receiver", base_color=(0.015, 0.65, 0.48, 1.0), roughness=0.60
        )
        b.add_sphere(
            "payload",
            0.020,
            physics=None,
            material=MaterialDesc(
                "pink_ball", base_color=(0.82, 0.003, 0.99, 1.0), roughness=0.85
            ),
        )
        for n, dx, dy, dz, hx, hy, hz in CUP:
            b.add_cube(n, (2 * hx, 2 * hy, 2 * hz), physics=None, material=mint)
        b.add_cube(
            "office_table",
            (1.30, 0.85, 0.06),
            pose=pose([0.3, -0.1, 0.73]),
            physics=None,
            material=MaterialDesc("desk", base_color=(0.38, 0.32, 0.23, 1.0)),
        )
        for xx in (-0.26, 0.86):
            for yy in (-0.46, 0.26):
                b.add_cube(
                    f"desk_leg_{xx}_{yy}",
                    (0.045, 0.045, 0.70),
                    pose=pose([xx, yy, 0.35]),
                    physics=None,
                    material=neutral,
                )
        b.add_light(
            LightDesc(
                "sun",
                light_type="DIRECTION",
                direction=(0.35, 0.35, -1.0),
                color=(1.0, 0.96, 0.90),
                intensity=1.7,
                shadow=False,
            )
        )
        b.add_light(
            LightDesc(
                "soft_fill",
                pose=pose([0.65, 1.55, 2.1]),
                light_type="POINT",
                intensity=8.0,
                color=(1, 1, 1),
            )
        )
        b.add_light(
            LightDesc(
                "fill",
                pose=pose([0.35, 0.1, 2.8]),
                light_type="POINT",
                intensity=9.0,
                color=(1, 1, 1),
            )
        )
        self.scene = b.finalize()
        self.robot = [self.scene.get_object(n) for n in names]
        self.box = self.scene.get_object("payload")
        self.group = self.scene.create_camera_group(
            "review_views", 960, 540, 2, headless=True
        )
        self.main_pose = look_at([1.60, -1.65, 1.61], [0.35, 0.02, 1.46])
        self.K = np.array([[235.0, 0, 480], [0, 235.0, 270], [0, 0, 1]], np.float32)
        self.main, self.wrist = self.scene.add_cameras(
            [
                CameraDesc(
                    "main",
                    pose=self.main_pose,
                    width=960,
                    height=540,
                    intrinsic=np.array(
                        [[710, 0, 480], [0, 710, 270], [0, 0, 1]], np.float32
                    ),
                    near=0.01,
                    far=30,
                    headless=True,
                ),
                CameraDesc(
                    "wrist",
                    width=960,
                    height=540,
                    intrinsic=self.K,
                    near=0.012,
                    far=30,
                    headless=True,
                ),
            ],
            camera_groups=self.group,
        )
        for c in (self.main, self.wrist):
            c.open_camera()
            c.enable_postprocessing(False, "OutputSRGB")
        rr = np.diag([1.0, -1.0, -1.0, 1.0])
        self.mount = rr @ look_at([0.02, -0.22, 0.045], [0.18, -0.01, 0.32])
        from ._vision import bind_sphere_fit

        self.fit = bind_sphere_fit(self.scene, out)

    def sync(self, body: np.ndarray) -> None:
        mats = [pose(np.array([-0.5, -0.5, -0.1]) + OFFSET)] + [
            transform(row) for row in body[:7]
        ]
        mats += [mats[-1] @ self.hand_fixed, transform(body[7]), transform(body[8])]
        for handle, m in zip(self.robot, mats):
            handle.set_world_pose(m)
        self.box.set_world_pose(transform(body[9]))
        self.wrist_pose = mats[7] @ self.mount
        self.wrist.set_world_pose(self.wrist_pose)
        for n, dx, dy, dz, *unused in self.cup:
            self.scene.get_object(n).set_world_pose(
                mats[7] @ pose([0.16 + dx, dy, 0.15 - dz])
            )

    def capture(self, p: dict) -> dict | None:
        self.sync(p["poses"])
        r = self.group.fetch_attachments(("color",), device="cpu", copy=True)
        images = np.asarray(r["attachments"]["color"])
        if not np.all(r["metadata"]["valid"]):
            raise RuntimeError("Incomplete synchronized camera pair")
        dst = self.out
        dst.mkdir(exist_ok=True)
        for i, n in enumerate(("main", "wrist")):
            if not cv2.imwrite(
                str(dst / ("%04d-%s.jpg" % (p["frame"], n))),
                cv2.cvtColor(images[i, :, :, :3], cv2.COLOR_RGB2BGR),
            ):
                raise OSError(f"Failed to save {n} camera frame")
        if p.get("track"):
            return self.fit.measure(
                images[:, :, :, :3],
                [self.main_pose, self.wrist_pose],
                [710.0, 235.0],
                OFFSET,
                int(r["metadata"]["frame_id"]),
                p["frame"],
            )
        return None


if __name__ == "__main__":
    out = Path(sys.argv[2])
    s = CommonScene(out, Path(sys.argv[3]), Path(sys.argv[4]))
    try:
        with Listener(sys.argv[1], family="AF_UNIX") as l, l.accept() as c:
            adapter = type(s.fit.renderers[0])
            c.send({"renderer": adapter.__module__ + "." + adapter.__qualname__})
            while True:
                msg = c.recv()
                if msg is None:
                    break
                try:
                    c.send((True, s.capture(msg)))
                except Exception:
                    c.send((False, traceback.format_exc()))
                    break
    finally:
        s.scene.close()
