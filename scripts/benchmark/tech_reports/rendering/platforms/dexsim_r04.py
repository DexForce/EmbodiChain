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

"""Run the native DexSim SDK arm of R-04."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..experiments._r04_workload import (
    ARENA_SPACING_M,
    BODY_POSITION_M,
    PHYSICS_DT_S,
    RENDER_DT_S,
    Workload,
    rotation_error,
)

__all__ = ["DexSimScene"]


class DexSimScene:
    """Batch one public Scene, one CameraGroup and one Direct GPU PhysX view."""

    def __init__(self, config: dict, workload: Workload) -> None:
        self.config = config
        self.workload = workload
        self.count = config["arenas"]
        self.world = self.scene = self.camera_batch = self.body_batch = self.group = (
            None
        )

    def setup(self) -> None:
        """Create the renderer, replicated scene, physical state and camera batch."""
        import dexsim
        import torch
        from dexsim import spawn

        self.torch = torch
        self.device = torch.device("cuda:0")
        self.sdk = dexsim
        cfg = dexsim.WorldConfig()
        cfg.open_windows = cfg.init_ground = cfg.show_axis = False
        cfg.backend = dexsim.types.Backend.VULKAN
        cfg.renderer = dexsim.types.Renderer.FASTRT
        cfg.gpu_id = 0  # CUDA ordinal under the worker's single-UUID mask.
        cfg.enable_gpu_sim = cfg.direct_gpu_api = True
        cfg.scene_node_capacity = max(
            65536, self.count * (len(self.workload.objects) + 8)
        )
        cfg.raytrace_config.spp = cfg.raytrace_config.render_iterations_per_frame = 1
        cfg.raytrace_config.min_bounces = 1
        cfg.raytrace_config.max_bounces = 8
        cfg.set_rt_render_modes(
            window=dexsim.types.RTRenderMode.DLSS_RR,
            offscreen=dexsim.types.RTRenderMode.DLSS_RR,
        )
        cfg.dlss_config.dlss_quality = self.config["quality"]
        cfg.dlss_config.tiled_enabled = True
        cfg.dlss_config.tiled_gutter_pixels = 0
        cfg.dlss_config.tiled_overscan_pixels = 0
        cfg.dlss_config.frame_time_delta_ms = 1000 * RENDER_DT_S
        cfg.postprocess_config.tone_mapping_enabled = False
        self.world = dexsim.World(cfg)
        self.world.set_manual_update(True)
        self.world.set_manual_update_realtime(False)
        self.world.enable_physics(True)

        builder = spawn.SceneBuilder(self.world)
        for obj in self.workload.objects:
            self._add_object(spawn, builder, obj)
        light = self.workload.lighting
        builder.add_light(
            spawn.LightDesc(
                "benchmark_sun",
                light_type="DIRECTION",
                direction=tuple(light["direction"]),
                color=tuple(light["color"]),
                intensity=12.0,
                per_env=False,
            )
        )
        builder.replicate(
            self.count, spacing=(ARENA_SPACING_M, ARENA_SPACING_M, 0.0), clone=True
        )
        self.scene = builder.finalize()
        self.scene.set_environment_lighting(
            mode="constant", intensity=15.0, emission=(1.0, 1.0, 1.0)
        )
        self.world.init_gpu_physics()
        if not self.world.get_physics_scene().is_direct_gpu():
            raise RuntimeError("DexSim R-04 requires PhysX Direct GPU")

        arenas = [f"env_{index}" for index in range(self.count)]
        self.body_batch = self.scene.create_rigid_body_batch(
            [self.scene.get_object(f"{arena}/blue_block") for arena in arenas]
        )
        self.pose = torch.zeros(
            (self.count, 7), dtype=torch.float32, device=self.device
        )
        self.initial = self.pose.clone()
        self.initial[:, 3] = 1
        self.initial[:, 4:] = torch.tensor(BODY_POSITION_M, device=self.device)
        self._check_body_rows(self.body_batch.apply_pose(self.initial))
        velocity = torch.zeros((self.count, 3), device=self.device)
        self._check_body_rows(self.body_batch.apply_linear_velocity(velocity))
        velocity[:, 2] = 1
        self._check_body_rows(self.body_batch.apply_angular_velocity(velocity))
        self.step()
        self.world.enable_physics(self.config["mode"] == "simulation")

        size = self.config["size"]
        flags = dexsim.render.ViewFlags.COLOR | dexsim.render.ViewFlags.DEPTH
        self.group = self.scene.create_camera_group(
            "r04", size, size, self.count, view_flags=flags
        )
        lens = self.workload.camera_model
        cameras = self.scene.add_cameras(
            [
                spawn.CameraDesc(
                    "camera",
                    width=size,
                    height=size,
                    view_flags=flags,
                    fov=lens["horizontal_fov_deg"],
                    near=lens["near_m"],
                    far=lens["far_m"],
                )
                for _ in arenas
            ],
            arenas,
            camera_groups=self.group,
        )
        if len(cameras) != self.count:
            raise RuntimeError("DexSim camera count mismatch")
        self.camera_batch = self.scene.create_camera_batch(cameras)
        views = self.workload.views
        self.camera_batch.look_at(
            [view["eye"] for view in views],
            [view["target"] for view in views],
            [view["up"] for view in views],
            frame="arena",
        )
        for camera in cameras:
            camera.open_camera()
            camera.enable_depth()
        self.synchronize()

    def _add_object(self, spawn: Any, builder: Any, obj: dict) -> None:
        geometry = obj["geometry"]
        kind = geometry["kind"]
        if kind == "box":
            geom = spawn.GeometryDesc.cube(tuple(geometry["size"]))
        elif kind == "sphere":
            geom = spawn.GeometryDesc.sphere(geometry["radius"])
        elif kind == "mesh":
            with np.load(
                self.workload.asset_dir / geometry["path"], allow_pickle=False
            ) as mesh:
                geom = spawn.GeometryDesc.mesh(
                    vertices=mesh["vertices"],
                    triangles=mesh["triangles"],
                    normals=mesh["normals"],
                )
        else:
            raise ValueError(f"Unexpected Preview V4 geometry: {kind}")

        uid = obj["uid"]
        material = obj["material"]
        native_material = obj.get("dexsim_material") or {
            "base_color": (*material["base_color_linear"], 1.0),
            "roughness": material["roughness"],
            "metallic": material["metallic"],
        }
        appearance = spawn.MaterialDesc(
            f"{uid}_material", color_space="linear", **native_material
        )
        physics = spawn.RigidBodyPhysicsDesc.static()
        if uid == "blue_block":
            physics = spawn.RigidBodyPhysicsDesc.dynamic(
                mass=1.0,
                dexsim=spawn.DexsimPhysicsDesc(
                    has_gravity=False,
                    linear_damping=0.0,
                    angular_damping=0.0,
                    sleep_threshold=0.0,
                ),
            )
        builder.add_mesh_object(
            spawn.MeshObjectDesc(
                name=uid,
                pose=np.asarray(obj["world_from_object"], dtype=np.float32),
                renders=[spawn.RenderDesc.from_geometry(geom, material=appearance)],
                collisions=[spawn.CollisionDesc.from_geometry(geom)],
                physics=physics,
            )
        )

    def _check_body_rows(self, rows: int) -> None:
        if rows != self.count:
            raise RuntimeError(
                f"DexSim rigid body batch completed {rows}/{self.count} rows"
            )

    def synchronize(self) -> None:
        """Wait for CUDA work on the selected device."""
        self.torch.cuda.synchronize(self.device)

    def step(self) -> None:
        """Advance a single Direct GPU physics step to completion."""
        self.world.update(PHYSICS_DT_S)
        self.synchronize()

    def render(self) -> None:
        """Finish one ordered photograph without reading images back."""
        status = self.group.apply_ordered()
        if status != 0:
            raise RuntimeError(f"DexSim ordered render failed: {status}")
        self.synchronize()

    def prime(self) -> None:
        """Establish the first completed exposure and its native sequence ID."""
        logger = self.sdk.utility
        original = logger.get_verbosity_level()
        logger.set_verbosity_level(logger.VerbosityLevel.Debug)
        try:
            packet = self.group.fetch_attachments((), device="cpu")
        finally:
            logger.set_verbosity_level(original)
        self.first_frame_id = int(packet["metadata"]["frame_id"])

    def capture(self, exposures: int, steps: int) -> tuple[dict, dict]:
        """Capture one additional exposure and verify the rigid body state."""
        packet = self.group.fetch_attachments(
            ("color", "depth"), device="cpu", copy=True
        )
        metadata = packet["metadata"]
        frame_id = int(metadata["frame_id"])
        if (
            frame_id - self.first_frame_id != exposures
            or len(metadata["valid"]) != self.count
            or not np.all(metadata["valid"])
            or not np.all(metadata["intrinsics_valid"])
        ):
            raise RuntimeError("DexSim sequence, camera slots or intrinsics mismatch")
        self._check_body_rows(self.body_batch.fetch_pose(self.pose))
        self.synchronize()
        poses = self.pose.cpu().numpy()
        metrics = rotation_error(
            poses, self.initial.cpu().numpy(), (steps + 1) * PHYSICS_DT_S
        )
        return {
            "rgb": np.asarray(packet["attachments"]["color"])[..., :3],
            "depth": np.asarray(packet["attachments"]["depth"]),
            "camera_poses": self.camera_batch.fetch_pose(frame="arena"),
            "intrinsics": np.asarray(metadata["intrinsics"]),
            "body_poses": poses,
        }, {
            **metrics,
            "first_frame_id": self.first_frame_id,
            "capture_frame_id": frame_id,
            "camera_exposures": exposures,
        }

    def runtime(self) -> dict:
        """Describe the native batch paths and configured RR options."""
        return {
            "dexsim_version": self.sdk.__version__,
            "dexsim_commit": self.sdk.__commit_id__,
            "torch_version": self.torch.__version__,
            "renderer": "FastRT",
            "physics": "PhysX Direct GPU",
            "camera_count": self.count,
            "camera_groups": 1,
            "directional_lights": 1,
            "effective_lighting": {"directional": 12.0, "environment": 15.0},
            "creation": {
                "arenas": "SceneBuilder.replicate",
                "cameras": "Scene.add_cameras",
            },
            "rr_requested": True,
            "tone_mapping": False,
            "render_dt_s": RENDER_DT_S,
            "samples_per_pixel": 1,
            "max_bounces": 8,
            "rgb_delivery": "native display sRGB RGBD target",
        }

    def close(self) -> None:
        """Release batch handles and then the native world."""
        self.camera_batch = self.body_batch = self.group = None
        if self.scene is not None:
            self.scene.close()
        self.scene = self.world = None
