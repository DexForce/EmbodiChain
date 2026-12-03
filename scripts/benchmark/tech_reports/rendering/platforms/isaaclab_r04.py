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

"""Run the Isaac Lab EA RTX/PhysX arm of R-04."""

from __future__ import annotations

import math
import os
from importlib.metadata import version
from typing import Any

import numpy as np

from ..experiments._r04_workload import (
    ARENA_SPACING_M,
    BODY_POSITION_M,
    PHYSICS_DT_S,
    RENDER_DT_S,
    Workload,
    pose_matrices,
    rotation_error,
)

__all__ = ["IsaacLabScene", "rtx_settings", "srgb_lut"]

_CLAMP_KEYS = (
    "/rtx/post/tonemap/op",
    "/rtx/post/tonemap/enableSrgbToGamma",
    "/rtx/post/colorcorr/enabled",
    "/rtx/post/colorgrad/enabled",
    "/rtx/post/tonemap/ocio/enabled",
)


def srgb_lut() -> np.ndarray:
    """Build the IEC sRGB encoding table for RTX linear UNORM8 output."""
    linear = np.arange(256, dtype=np.float64) / 255
    encoded = np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
    )
    return np.rint(np.clip(encoded, 0, 1) * 255).astype(np.uint8)


def rtx_settings(quality: int) -> dict:
    """Match source Q2/Balanced and Q3/Quality RTX settings."""
    return {
        "/rtx/rendermode": "RealTimePathTracing",
        "/rtx/post/aa/op": 3,
        "/rtx/post/dlss/execMode": {2: 1, 3: 2}[quality],
        "/rtx-transient/dldenoiser/enabled": True,
        "/rtx-transient/dlssg/enabled": False,
        "/rtx/post/histogram/enabled": False,
        "/rtx/rtpt/maxBounces": 8,
        "/rtx/directLighting/sampledLighting/samplesPerPixel": 1,
        "/rtx/post/tonemap/op": 0,
        "/rtx/post/tonemap/exposureTime": 0.02,
        "/rtx/post/tonemap/fNumber": 5.0,
        "/rtx/post/tonemap/filmIso": 100.0,
        "/rtx/post/tonemap/responsivity": 1.1026709079742432,
        "/rtx/post/tonemap/enableSrgbToGamma": False,
        "/rtx/post/tonemap/ocio/enabled": False,
        "/rtx/post/colorcorr/enabled": False,
        "/rtx/post/colorgrad/enabled": False,
        "/rtx/sceneDb/ambientLightIntensity": 0.0,
    }


def _tensor(value: Any) -> Any:
    """Access the public Torch view of an Isaac Lab ProxyArray."""
    return value.torch if hasattr(value, "torch") else value


def _arena_order(offsets: np.ndarray, plan_offsets: np.ndarray) -> np.ndarray:
    # Camera and PhysX row order can differ from the numeric arena order.
    lookup = {
        tuple(point): index for index, point in enumerate(np.round(plan_offsets, 3))
    }
    rows = np.array([lookup.get(tuple(point), -1) for point in np.round(offsets, 3)])
    if sorted(rows.tolist()) != list(range(len(plan_offsets))):
        raise RuntimeError(
            "Isaac Lab rows could not be matched to the arena clone plan"
        )
    return np.argsort(rows)


class IsaacLabScene:
    """Batch one USD/PhysX clone plan and one RTX camera render product."""

    def __init__(self, config: dict, workload: Workload) -> None:
        self.config = config
        self.workload = workload
        self.count = config["arenas"]
        self.app = None

    def setup(self) -> None:
        """Launch Kit and initialize USD clones, Direct GPU state and RTX cameras."""
        from isaaclab.app import AppLauncher

        scratch = os.path.relpath(self.config["scratch"])
        kit_args = (
            "--allow-root --/renderer/multiGpu/enabled=false "
            f"--/app/userConfigPath={scratch}/kit-user.json "
            f"--/app/tokens/cache={scratch}/kit-cache "
            f"--/app/tokens/data={scratch}/kit-data "
            f"--/app/tokens/logs={scratch}/kit-logs "
            f"--/log/file={scratch}/kit.log"
        )
        self.app = AppLauncher(
            headless=True,
            enable_cameras=True,
            device="cuda:0",
            multi_gpu=False,
            kit_args=kit_args,
        ).app

        import omni.usd
        import torch
        from isaaclab import cloner
        from isaaclab import sim as sim_utils
        from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab_physx.renderers import (
            IsaacRtxRendererCfg,
            IsaacRtxRendererGlobalSettingsCfg,
        )

        self.torch = torch
        self.requested = rtx_settings(self.config["quality"])
        render_cfg = IsaacRtxRendererCfg(
            global_settings=IsaacRtxRendererGlobalSettingsCfg(
                antialiasing_mode="DLSS",
                enable_dlssg=False,
                enable_dl_denoiser=True,
                dlss_mode=self.requested["/rtx/post/dlss/execMode"],
                max_bounces=8,
                carb_settings=self.requested,
            ),
            enable_scene_partitioning=True,
        )
        self.sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=PHYSICS_DT_S,
                device="cuda:0",
                gravity=(0.0, 0.0, 0.0),
                visualizer_cfgs=[],
            )
        )
        stage = omni.usd.get_context().get_stage()
        self._author_stage(stage)

        size = self.config["size"]
        lens = self.workload.camera_model
        width_over_focal = 2 * math.tan(math.radians(lens["horizontal_fov_deg"]) / 2)
        camera_spawn = sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            horizontal_aperture=24.0 * width_over_focal,
            clipping_range=(lens["near_m"], lens["far_m"]),
        )
        camera_spawn.func("/World/envs/env_0/Camera", camera_spawn)

        # A single plan publishes the source USD template and the PhysX rows.
        self.root_config = AssetBaseCfg(
            prim_path="/World/envs/env_.*",
            spawn=None,
            cloning_contexts=[cloner.UsdReplicateContext],
        )
        cloner.queue_replication(self.root_config)
        self.body = RigidObject(
            RigidObjectCfg(prim_path="/World/envs/env_.*/blue_block", spawn=None)
        )
        offsets = cloner.grid_transforms(self.count, ARENA_SPACING_M, device="cuda:0")[
            0
        ]
        plan = cloner.clone_plan_from_env_0(
            "/World/envs/env_0",
            "/World/envs/env_{}",
            self.count,
            "cuda:0",
            offsets,
            global_paths=("/World/Materials",),
        )
        cloner.replicate(plan, stage=stage)
        self.sim.render_context.get_renderer(render_cfg).prepare_stage(
            stage, self.count
        )
        self.camera = Camera(
            CameraCfg(
                prim_path="/World/envs/env_.*/Camera",
                width=size,
                height=size,
                update_latest_camera_pose=False,
                data_types=["rgb", "depth"],
                renderer_cfg=render_cfg,
                spawn=None,
            )
        )
        self.sim.reset()
        self.sim.set_setting("/app/player/playSimulations", False)
        if self.camera.num_instances != self.count:
            raise RuntimeError("Isaac Lab camera count mismatch")

        self.camera_offsets = _tensor(self.camera.data.pos_w).cpu().numpy().copy()
        plan_offsets = offsets.cpu().numpy()
        self.camera_order = _arena_order(self.camera_offsets, plan_offsets)
        views = [self.workload.views[index] for index in np.argsort(self.camera_order)]
        self.camera.set_world_poses_from_view(
            torch.tensor(
                self.camera_offsets + np.asarray([view["eye"] for view in views]),
                dtype=torch.float32,
                device="cuda:0",
            ),
            torch.tensor(
                self.camera_offsets + np.asarray([view["target"] for view in views]),
                dtype=torch.float32,
                device="cuda:0",
            ),
        )

        initial_world = _tensor(self.body.data.root_link_pose_w).clone()
        self.body_offsets = initial_world[:, :3].cpu().numpy() - np.asarray(
            BODY_POSITION_M
        )
        self.body_order = _arena_order(self.body_offsets, plan_offsets)
        initial_world[:, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0], device="cuda:0")
        self.initial_world = initial_world.cpu().numpy().copy()
        self.body.write_root_link_pose_to_sim_index(root_pose=initial_world)
        velocity = torch.zeros((self.count, 6), device="cuda:0")
        velocity[:, 5] = 1.0
        self.body.write_root_link_velocity_to_sim_index(root_velocity=velocity)
        self.step()
        self.sim.set_setting("/app/player/playSimulations", False)
        for key, value in self.requested.items():
            self.sim.set_setting(key, value)
        self.observed = {key: self.sim.get_setting(key) for key in self.requested}
        if self.observed != self.requested:
            raise RuntimeError(f"Isaac Lab renderer settings mismatch: {self.observed}")
        self.rgb_lut = torch.tensor(srgb_lut(), device="cuda:0")

    def _author_stage(self, stage: Any) -> None:
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

        UsdGeom.Xform.Define(stage, "/World/envs/env_0")
        for index, obj in enumerate(self.workload.objects):
            path = "/World/envs/env_0/" + obj["uid"]
            node = UsdGeom.Xform.Define(stage, path)
            matrix = np.asarray(obj["world_from_object"], dtype=float)
            if obj["uid"] == "blue_block":
                matrix = np.eye(4)
                matrix[:3, 3] = BODY_POSITION_M
            # The fixture uses column vectors. USD Gf uses row vectors.
            node.AddTransformOp().Set(Gf.Matrix4d(matrix.T.tolist()))
            geometry = obj["geometry"]
            kind = geometry["kind"]
            if kind == "box":
                shape = UsdGeom.Cube.Define(stage, path + "/Geometry")
                shape.CreateSizeAttr(1.0)
                shape.AddScaleOp().Set(Gf.Vec3f(*geometry["size"]))
            elif kind == "sphere":
                shape = UsdGeom.Sphere.Define(stage, path + "/Geometry")
                shape.CreateRadiusAttr(geometry["radius"])
            elif kind == "mesh":
                shape = UsdGeom.Mesh.Define(stage, path + "/Geometry")
                with np.load(
                    self.workload.asset_dir / geometry["path"], allow_pickle=False
                ) as mesh:
                    shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(mesh["vertices"]))
                    shape.CreateFaceVertexCountsAttr([3] * len(mesh["triangles"]))
                    shape.CreateFaceVertexIndicesAttr(
                        mesh["triangles"].reshape(-1).tolist()
                    )
                    shape.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(mesh["normals"]))
                shape.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                shape.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                UsdPhysics.MeshCollisionAPI.Apply(
                    shape.GetPrim()
                ).CreateApproximationAttr("none")
            else:
                raise ValueError(f"Unexpected Preview V4 geometry: {kind}")
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            if obj["uid"] == "blue_block":
                UsdPhysics.RigidBodyAPI.Apply(node.GetPrim())
                UsdPhysics.MassAPI.Apply(node.GetPrim()).CreateMassAttr(1.0)
                body = PhysxSchema.PhysxRigidBodyAPI.Apply(node.GetPrim())
                body.CreateDisableGravityAttr(True)
                body.CreateLinearDampingAttr(0.0)
                body.CreateAngularDampingAttr(0.0)
                body.CreateSleepThresholdAttr(0.0)

            material = UsdShade.Material.Define(stage, f"/World/Materials/m{index}")
            shader = UsdShade.Shader.Define(stage, f"/World/Materials/m{index}/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            mat = obj["material"]
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*mat["base_color_linear"])
            )
            for name, value in (
                ("roughness", mat["roughness"]),
                ("metallic", mat["metallic"]),
                ("ior", mat.get("ior", 1.5)),
                ("opacity", 1.0 - mat.get("transmission", 0.0)),
            ):
                shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(float(value))
            material.CreateSurfaceOutput().ConnectToSource(
                shader.ConnectableAPI(), "surface"
            )
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)

        light = self.workload.lighting
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(3.0)
        sun.CreateNormalizeAttr(True)
        sun.CreateExposureAttr(0.0)
        sun.GetPrim().CreateAttribute(
            "omni:rtx:usdluxVersion", Sdf.ValueTypeNames.Int
        ).Set(2505)
        sun.CreateColorAttr(Gf.Vec3f(*light["color"]))
        sun.CreateAngleAttr(0.0)
        rotation = Gf.Rotation(
            Gf.Vec3d(0, 0, -1), Gf.Vec3d(*light["direction"])
        ).GetQuat()
        sun.AddOrientOp().Set(
            Gf.Quatf(rotation.GetReal(), Gf.Vec3f(rotation.GetImaginary()))
        )
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(0.15)
        dome.CreateExposureAttr(0.0)
        dome.GetPrim().CreateAttribute(
            "omni:rtx:usdluxVersion", Sdf.ValueTypeNames.Int
        ).Set(2505)
        dome.CreateColorAttr(Gf.Vec3f(1, 1, 1))

    def synchronize(self) -> None:
        """Wait for CUDA work on the selected device."""
        self.torch.cuda.synchronize("cuda:0")

    def step(self) -> None:
        """Advance a single GPU PhysX step and publish its readable body state."""
        self.sim.step(render=False)
        self.body.update(PHYSICS_DT_S)
        self.synchronize()

    def render(self) -> None:
        """Advance RTX render generation and finish GPU-resident RGBD delivery."""
        # Static exposures need a new render generation to invalidate Kit's pump key.
        self.sim.render()
        self.camera.update(RENDER_DT_S, force_recompute=True)
        self.output = dict(self.camera.data.output)
        if any(self.sim.get_setting(key) != self.requested[key] for key in _CLAMP_KEYS):
            raise RuntimeError("RTX Clamp RGB conversion settings changed")
        rgb = _tensor(self.output["rgb"])[..., :3]
        if rgb.dtype != self.torch.uint8:
            raise RuntimeError("Expected linear UNORM8 RTX Clamp output")
        self.output["rgb"] = self.rgb_lut[rgb.to(self.torch.long)]
        self.synchronize()

    def prime(self) -> None:
        """Establish one completed exposure and the initial physics step count."""
        self.render()
        self.first_exposures = _tensor(self.camera.frame).clone()
        self.initial_physics_steps = int(self.sim.get_physics_step_count())

    def capture(self, exposures: int, steps: int) -> tuple[dict, dict]:
        """Capture one extra exposure without advancing the rigid body state."""
        self.render()
        if self.sim.get_physics_step_count() - self.initial_physics_steps != steps:
            raise RuntimeError("Unexpected Isaac Lab physics steps")
        frame_delta = _tensor(self.camera.frame) - self.first_exposures
        if not bool((frame_delta == exposures).all()):
            raise RuntimeError("Stale or duplicated Isaac Lab camera exposure")

        self.body.update(PHYSICS_DT_S)
        pose = _tensor(self.body.data.root_link_pose_w).cpu().numpy().copy()
        initial = self.initial_world
        xyz_quat_to_quat_xyz = [3, 4, 5, 6, 0, 1, 2]
        metrics = rotation_error(
            pose[:, xyz_quat_to_quat_xyz],
            initial[:, xyz_quat_to_quat_xyz],
            (steps + 1) * PHYSICS_DT_S,
        )
        pose[:, :3] -= self.body_offsets
        rgb = _tensor(self.output["rgb"]).cpu().numpy()
        depth = _tensor(self.output["depth"]).cpu().numpy()
        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        positions = _tensor(self.camera.data.pos_w).cpu().numpy() - self.camera_offsets
        rotations = _tensor(self.camera.data.quat_w_opengl).cpu().numpy()
        return {
            "rgb": rgb[self.camera_order],
            "depth": depth[self.camera_order],
            "camera_poses": pose_matrices(positions, rotations)[self.camera_order],
            "intrinsics": _tensor(self.camera.data.intrinsic_matrices)
            .cpu()
            .numpy()[self.camera_order],
            "body_poses": pose[:, xyz_quat_to_quat_xyz][self.body_order],
        }, {**metrics, "camera_exposures": exposures}

    def runtime(self) -> dict:
        """Describe the engine versions and effective RTX settings."""
        return {
            "versions": {
                name: version(name)
                for name in ("isaaclab", "isaaclab_physx", "isaacsim", "torch")
            },
            "renderer": "Isaac RTX RealTimePathTracing",
            "physics": "GPU PhysX",
            "camera_count": self.count,
            "camera_groups": 1,
            "directional_lights": 1,
            "effective_lighting": {"directional": 3.0, "environment": 0.15},
            "creation": {
                "arenas": "clone_plan_from_env_0 / replicate",
                "cameras": "one Camera render product",
            },
            "renderer_settings": self.observed,
            "render_dt_s": RENDER_DT_S,
            "rgb_delivery": "RTX Clamp linear UNORM8, converted to display sRGB on CUDA",
        }

    def close(self) -> None:
        """Close the worker's Kit application and release its rendering resources."""
        if self.app is not None:
            self.app.close()
