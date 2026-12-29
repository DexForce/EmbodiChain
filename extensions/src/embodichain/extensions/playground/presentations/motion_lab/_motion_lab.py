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

"""Shared Motion Lab appearance and camera for live and recorded MicroDuck scenes."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.cfg import DenoisingCfg, DLSSCfg, RenderCfg, VisualObjectCfg
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.scene import declare_fragment
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.sim.shapes import CubeCfg, CylinderCfg, MeshCfg, SphereCfg

from ...scenarios.microduck._catalog import REPLAYS
from ._venue import Surface, add_lighting, load_layout, venue_fragment

if TYPE_CHECKING:
    import mujoco

__all__: list[str] = []


def _material(row: dict, texture: Path | None = None) -> VisualMaterialCfg:
    """Use satin finishes for the robot and physically readable task props."""
    name = row["material"] or row["name"]
    color = row["color"][:3] + [1.0]
    roughness, metallic = 0.48, 0.08
    if row["actor"]:
        roughness = 0.29
        if any(
            word in name for word in ("leg", "yaw", "bearing", "ankle", "case", "xl330")
        ):
            roughness, metallic = 0.40, 0.20
        if any(word in name for word in ("lens", "noenoeil", "camera")):
            roughness, metallic = 0.21, 0.17
        if any(word in name for word in ("sole", "tire", "wheel")):
            roughness, metallic = 0.58, 0.04
    elif "mat_collision" in name:
        color, roughness = [0.24, 0.40, 0.46, 1], 0.71
    elif "corridor" in name or "wall" in name:
        color, roughness = [0.41, 0.47, 0.50, 1], 0.56
    elif "pillar" in name or "desk_leg" in name:
        color, roughness, metallic = [0.25, 0.31, 0.34, 1], 0.48, 0.22
    elif "platform" in name or "desktop" in name:
        color, roughness = [0.60, 0.57, 0.49, 1], 0.36
    elif "tread" in name or "rail" in name:
        color, roughness, metallic = [0.35, 0.44, 0.46, 1], 0.42, 0.22
    elif "ball" in name:
        color, roughness = [0.94, 0.46, 0.14, 1], 0.42
    if texture:
        color, roughness, metallic = [1, 1, 1, 1], 0.54, 0.0
    return VisualMaterialCfg(
        uid=f"part_{name.replace('/', '_')}",
        base_color=color,
        roughness=roughness,
        metallic=metallic,
        base_color_texture=str(texture) if texture else None,
    )


def _shape(row: dict, material: VisualMaterialCfg, archive):
    kind = row["type"]
    size = np.asarray(row["size"])
    if kind == "mesh":
        mesh = row["mesh"]
        return (
            MeshCfg(
                vertices=archive[mesh + "_vertices"],
                triangles=archive[mesh + "_faces"],
                normals=(
                    archive[mesh + "_normals"] if mesh + "_normals" in archive else None
                ),
                uv_coords=archive[mesh + "_uv"] if mesh + "_uv" in archive else None,
                visual_material=material,
            ),
            None,
        )
    if kind == "box":
        return CubeCfg(size=(2 * size).tolist(), visual_material=material), None
    if kind == "cylinder":
        return (
            CylinderCfg(radius=size[0], half_height=size[1], visual_material=material),
            None,
        )
    if kind == "sphere":
        return SphereCfg(radius=size[0], resolution=36, visual_material=material), None
    if kind == "ellipsoid":
        return SphereCfg(radius=1.0, resolution=28, visual_material=material), tuple(
            size
        )
    if kind == "capsule":
        from trimesh.creation import capsule

        mesh = capsule(height=2 * size[1], radius=size[0])
        return (
            MeshCfg(
                vertices=mesh.vertices,
                triangles=mesh.faces,
                normals=mesh.vertex_normals,
                visual_material=material,
            ),
            None,
        )
    raise ValueError(f"Unsupported measured presentation shape {kind!r}")


def _fixture_markings(parts: list[dict], first: np.ndarray) -> VisualObjectCfg | None:
    """Mark real take-off and contact surfaces using their recorded world sizes."""
    accents = Surface()
    for i, part in enumerate(parts):
        name = part["name"]
        if part["actor"] or part["type"] != "box":
            continue
        x, y, z = first[i, :3, 3]
        hx, hy, hz = part["size"]
        if (
            "platform_collision" in name
            or "platform_a_collision" in name
            or "platform_b_collision" in name
        ):
            for side in (-1, 1):
                a, b = x - hx + 0.018, x + hx - 0.018
                accents.line(
                    (a, y + side * (hy - 0.021)),
                    (b, y + side * (hy - 0.021)),
                    0.008,
                    z + hz + 0.001,
                )
        if "mat_collision" in name:
            for xx, sign in ((x - hx + 0.046, 1), (x + hx - 0.046, -1)):
                for yy, ys in ((y - hy + 0.035, 1), (y + hy - 0.035, -1)):
                    accents.line(
                        (xx, yy), (xx + sign * 0.065, yy), 0.007, z + hz + 0.0008
                    )
                    accents.line(
                        (xx, yy), (xx, yy + ys * 0.045), 0.007, z + hz + 0.0009
                    )
        if "corridor" in name:
            # The ruler is placed on the front exterior, away from the bracing faces.
            y_front = y - hy - 0.001
            exterior = x + math.copysign(hx * 0.50, x)
            for level in np.arange(max(0.05, z - hz + 0.08), z + hz - 0.035, 0.10):
                half = 0.011 if int(round(level * 10)) % 5 == 0 else 0.006
                accents.face(
                    (
                        (exterior - half, y_front, level - 0.002),
                        (exterior + half, y_front, level - 0.002),
                        (exterior + half, y_front, level + 0.002),
                        (exterior - half, y_front, level + 0.002),
                    )
                )
    if not accents.faces:
        return None
    return accents.config(
        "fixture_markings",
        VisualMaterialCfg(
            uid="lab_fixture_marks", base_color=[0.86, 0.72, 0.48, 1], roughness=0.51
        ),
    )


def camera_rail(
    policy: str,
    center: np.ndarray,
    wide: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Select a camera rail that includes both the contact point and the task prop."""
    targets = center.copy()
    if policy.startswith("kick"):
        targets[:] = [0.57, 0, 0.115]
        offset, focal = (0.49, -1.51, 0.46), 0.86
    elif policy == "basketball":
        targets[:, 2] = 0.247
        offset, focal = (0.55, -0.95, 0.27), 0.93
    elif policy == "backflip":
        targets[:] = [0.44, -0.012, 0.70]
        offset, focal = (1.02, -2.50, 0.48), 0.83
    elif policy == "long-jump":
        targets[:] = [0.12, -0.018, 0.244]
        offset, focal = (0.55, -1.45, 0.45), 0.91
    elif policy.startswith("chimney"):
        targets[:, :2] = (0, 0)
        targets[:, 2] = np.clip(center[:, 2], 0.33, 2.29)
        offset, focal = (0.071, -1.27, 0.14), 1.11
    elif policy.startswith("desk"):
        targets[:] = [0.47, -0.02, 0.41]
        offset, focal = (-0.79, -1.57, 0.20), 0.97
    elif "swizzle" in policy or policy.startswith("roller"):
        targets[:, 0] = 0.32 + 0.47 * (center[:, 0] - center[0, 0])
        targets[:, 1] *= 0.45
        targets[:, 2] = 0.100
        offset, focal = (0.59, -1.02, 0.26), 1.04
    else:
        targets[:, 0] = 0.06 + 0.78 * (center[:, 0] - center[0, 0])
        targets[:, 1] = 0.35 * (center[:, 1] - center[0, 1])
        targets[:, 2] = 0.121 + 0.25 * (center[:, 2] - 0.12)
        offset, focal = (0.45, -0.83, 0.24), 1.13
    if wide:
        if policy.startswith("chimney"):
            targets[:] = (0, 0, 1.23)
            offset, focal = (0.10, -3.84, 0.45), 0.82
        else:
            targets[:, 2] += 0.14
            offset = (0.86 * offset[0], 1.49 * offset[1], 0.60 * offset[2])
            focal *= 0.87
    return targets + offset, targets, focal


def zone_for(policy: str, layout: dict, zone: str | None = None) -> str:
    """Resolve the release motion to exactly one render bay."""
    zones = layout["zones"]
    if zone is None:
        replay = REPLAYS.get(policy)
        motion = replay.motion if replay is not None else policy
        matches = [name for name, bay in zones.items() if motion in bay["motions"]]
        if len(matches) != 1:
            raise ValueError(f"Choose a --bay for {policy}: {', '.join(zones)}")
        (zone,) = matches
    elif zone not in zones:
        raise ValueError(f"Unknown bay {zone!r}; choose from: {', '.join(zones)}")
    return zone


def render_cfg(
    fps: int, spp: int = 5, exposure: float = 1.15, denoiser: str = "dlss"
) -> RenderCfg:
    """Share exposure, lighting integration, and denoising between both viewers."""
    return RenderCfg(
        renderer="rt",
        spp=spp,
        tone_mapping_enabled=True,
        tone_mapping_type="aces",
        tone_mapping_exposure=exposure,
        min_bounces=3,
        max_bounces=7,
        denoising=DenoisingCfg(window=denoiser, offscreen=denoiser),
        dlss=DLSSCfg(
            dlss_quality=3, tiled_enabled=False, frame_time_delta_ms=1000 / fps
        ),
    )


class MotionLab:
    """Bind render-only robot parts, props and venue before the World is prepared."""

    def __init__(
        self,
        sim: SimulationManager,
        layout: dict,
        zone: str,
        textures: Path,
        scratch: Path,
        parts: list[dict],
        geometry: Mapping[str, np.ndarray],
        first: np.ndarray,
        eye: np.ndarray,
        target: np.ndarray,
        focal: float,
        width: int,
        height: int,
    ) -> None:
        markings = _fixture_markings(parts, first)
        declare_fragment(sim, venue_fragment(layout, zone, textures, scratch, markings))
        add_lighting(sim, zone)
        # Keep handles to the moving meshes for per-frame pose updates.
        objects = []
        textures_by_key = {}
        for i, row in enumerate(parts):
            texture = None
            key = row.get("texture")
            if key and key in geometry:
                if key not in textures_by_key:
                    texture = scratch / f"replay_texture_{i:03d}.png"
                    Image.fromarray(geometry[key]).save(texture)
                    textures_by_key[key] = texture
                texture = textures_by_key[key]
            shape, scale = _shape(row, _material(row, texture), geometry)
            objects.append(
                sim.add_visual_object(
                    VisualObjectCfg(
                        uid=f"replay_part_{i:03d}", shape=shape, body_scale=scale
                    ),
                )
            )
        lens = focal * width
        camera = sim.add_sensor(
            CameraCfg(
                uid="lab_camera",
                width=width,
                height=height,
                near=0.013,
                far=30,
                enable_color=True,
                enable_depth=False,
                intrinsics=(lens, lens, width / 2, height / 2),
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=tuple(eye),
                    target=tuple(target),
                    up=(0, 0, 1),
                ),
            )
        )

        self.sim, self.objects, self.camera = sim, objects, camera
        self.size = (height, width, 3)
        self._warm = False

    def update(
        self,
        poses: np.ndarray,
        eye: np.ndarray,
        target: np.ndarray,
        moving: np.ndarray | None = None,
    ) -> None:
        """Apply all initial transforms, then update just the moving parts."""
        indices = range(len(self.objects)) if moving is None else moving
        for index in indices:
            self.objects[index].set_local_pose(
                torch.from_numpy(poses[index : index + 1])
            )
        self.camera.look_at(
            torch.as_tensor(eye[None], dtype=torch.float32),
            torch.as_tensor(target[None], dtype=torch.float32),
        )

    def image(self) -> np.ndarray:
        if not self._warm:
            # Initialize the temporal denoiser before showing the first frame.
            for _ in range(7):
                self.sim.render_camera_group([self.camera.group_id])
            self._warm = True
        self.sim.render_camera_group([self.camera.group_id])
        self.camera.update(fetch_only=True)
        rgb = self.camera.get_data()["color"][0].cpu().numpy()[..., :3]
        if rgb.shape != self.size:
            raise RuntimeError(f"Unexpected native camera frame {rgb.shape}")
        return np.ascontiguousarray(rgb)


class LiveMotionLab:
    """Feed motion-lab visuals directly from measured transforms at video cadence."""

    def __init__(self, name: str, textures: Path, scratch: Path) -> None:
        from ...scenarios.microduck._replay import CONTROL_HZ, FPS

        self.name = name
        self.textures = textures / "cinema_assets"
        self.scratch = scratch
        self.render_cfg = render_cfg(FPS)
        self.interval = CONTROL_HZ // FPS
        self.width, self.height = 1280, 720
        self.window = None

    def bind(
        self, sim: SimulationManager, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        """Create render-only entities in the existing World before it is finalized."""
        from ._geometry import SceneGeometry

        geometry = self.geometry = SceneGeometry(model, data)
        self.origin = data.xpos[geometry.root].copy()
        self.center = self.origin.copy()
        self.moving = np.flatnonzero(
            model.body_weldid[model.geom_bodyid[geometry.geoms]] != 0
        )
        layout = load_layout()
        self.zone = zone_for(self.name, layout)
        eyes, targets, focal = camera_rail(self.name, self.origin[None])
        self.lab = MotionLab(
            sim,
            layout,
            self.zone,
            self.textures,
            self.scratch,
            geometry.parts,
            geometry.meshes,
            geometry.poses(),
            eyes[0],
            targets[0],
            focal,
            self.width,
            self.height,
        )

    def is_running(self) -> bool:
        return self.window is not None and self.window.is_running()

    def poll(self, control_step: int) -> str | None:
        from embodichain.lab.visualization._camera_viewer import SceneViewer

        if self.window is None:
            self.window = SceneViewer(
                self.width, self.height, title="EmbodiChain Playground"
            )
        if not self.window.poll():
            return "viewer closed"
        if control_step % self.interval:
            return None
        data = self.geometry.data
        # The offline camera smooths a complete trace. Live follow uses only
        # the measured past and keeps the original first-frame rail anchor.
        self.center += 0.30 * (data.xpos[self.geometry.root] - self.center)
        eyes, targets, _ = camera_rail(self.name, np.stack((self.origin, self.center)))
        target = targets[-1]
        eye = self.window.eye(eyes[-1], target)
        self.lab.update(
            self.geometry.poses(), eye, target, self.moving if control_step else None
        )
        self.window.show(data.time, self.lab.image())
        return None

    def close(self) -> None:
        if self.window is not None:
            self.window.close()
            self.window = None
