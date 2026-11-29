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

"""Run four upstream Alloy authored scenes inside a DexSim Newton provider.

Particle trajectories are read from the host Scene particle-set handle.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import alloy
import dexsim
import numpy as np
from dexsim.engine.newton_physics import NewtonCfg, RegisteredNewtonSolverCfg
from dexsim.engine.newton_physics.backend_registry import get_newton_backend
from dexsim.spawn import (
    FluidRenderMode,
    GeometryDesc,
    RigidBodyPhysicsDesc,
    SceneBuilder,
)

CASES = (
    "cloth_on_ball",
    "cloth_and_rigid",
    "soft_fluid_cup",
    "tilt_pour",
    "floating_box",
)


def recipe(case: str) -> tuple[alloy.Scene, str, float]:
    """Construct the source geometry, material and solver-routing inputs."""
    if case == "cloth_on_ball":
        scene = alloy.Scene(dt=0.01)
        scene.add_ground()
        scene.add_sphere("ball", 0.2, pos=(0, 0, 0.4), static=True)
        scene.add_cloth(
            "cloth", size=(0.8, 0.8), pos=(0, 0, 0.7), resolution=25, mass=0.15
        )
        return scene, "cloth", 2.5
    if case == "cloth_and_rigid":
        scene = alloy.Scene(dt=0.01)
        scene.add_ground()
        scene.add_box("table", size=(0.4, 0.4, 0.3), pos=(0, 0, 0.15), static=True)
        scene.add_cloth(
            "sheet", size=(0.5, 0.5), pos=(0, 0, 0.35), resolution=15, mass=0.08
        )
        scene.add_sphere("ball", 0.03, pos=(0.05, 0, 0.6), mass=0.05)
        return scene, "sheet", 1.0
    if case == "soft_fluid_cup":
        scene = alloy.Scene()
        scene.add_ground()
        scene.add_object("cup", "tumbler_pp", pos=(0, 0, 0), static=True)
        scene.add_object("water", "water_tumbler_200ml", pos=(0, 0, 0.0232))
        return scene, "water", 0.5
    if case == "floating_box":
        scene = alloy.Scene(dt=0.005)
        scene.add_open_box(
            "tank", inner=(0.08, 0.08, 0.08), wall=0.008, pos=(0, 0, 0), static=True
        )
        scene.add_liquid("water", size=(0.072, 0.072, 0.04), pos=(0, 0, 0.0285))
        scene.add_box(
            "float",
            size=(0.04, 0.04, 0.024),
            pos=(0, 0, 0.064),
            mass=600 * 0.04 * 0.04 * 0.024,
        )
        return scene, "water", 1.0
    if case != "tilt_pour":
        raise ValueError(case)
    scene = alloy.Scene(dt=0.005)
    scene.add_ground()
    scene.add_open_box(
        "jug", inner=(0.05,) * 3, wall=0.004, pos=(-0.06, 0, 0.12), kinematic=True
    )
    scene.add_liquid("water", size=(0.044, 0.044, 0.02), pos=(-0.06, 0, 0.135))
    scene.add_open_cylinder(
        "cup", inner_radius=0.035, depth=0.06, wall=0.004, pos=(0.009, 0, 0)
    )
    return scene, "water", 3.5


def simulate(
    case: str,
    out: Path,
    *,
    camera_checkout: Path | None = None,
    camera_denoise: str | None = None,
    dexsim_camera: Path | None = None,
) -> None:
    """Materialize the published topology and step it with the named Alloy extension."""
    camera = None
    host_camera = None
    if dexsim_camera is not None:
        from render_dexsim import (
            ReviewCamera,
            native_material,
            rigid_geometry,
            world_config,
        )
        from dexsim.spawn import FluidMeshSurfaceRenderDesc
        from PIL import Image

        if case == "floating_box":
            raise ValueError("No aligned review view for the buoyancy diagnostic")
    if camera_denoise is not None and camera_checkout is None:
        raise ValueError("camera_denoise requires camera_checkout")
    if camera_checkout is not None:
        from render_official import VIEWS, gate_look

        if case not in VIEWS:
            raise ValueError(f"No review camera for {case}")
    source, name, seconds = recipe(case)
    cloth = case.startswith("cloth")
    ball = case == "cloth_and_rigid"
    # Ask Alloy for its actual cooked mesh / particle sampling, including card-based fills.
    preview = alloy.build(source, device="cuda:0")
    try:
        if dexsim_camera is not None:
            geometry = rigid_geometry(preview)
            skip_body = preview.index.bodies["ball"] if ball else None
        points = preview.state([name], world=0)[name + ".points"].copy()
        faces = preview.faces(name).copy() if cloth else None
        masses = preview.engine.model.particle_mass.numpy().copy()
        radius = float(preview.engine.model.particle_radius.numpy()[0])
    finally:
        preview.close()
    del preview
    options = {
        "scene": source.to_dict(),
        "particle_kind": "cloth" if cloth else "fluid",
        "particle_name": name,
    }
    floating = case == "floating_box"
    if ball or floating:
        options["free_body"] = "ball" if ball else "float"
    if dexsim_camera is None:
        cfg = dexsim.WorldConfig()
        cfg.open_windows = False
        cfg.init_ground = False
        cfg.use_default_physics = False
        cfg.renderer = dexsim.types.Renderer.NORENDER
    else:
        cfg = world_config()
    cfg.newton_cfg = NewtonCfg(
        device="cuda:0",
        dt=source.dt,
        num_substeps=1,
        sync_to_dexsim=dexsim_camera is not None,
        collision_pipeline_cfg=None,
        solver_cfg=RegisteredNewtonSolverCfg("alloy", options=options),
    )
    cfg.newton_cfg.use_cuda_graph = False
    world = dexsim.World(cfg)
    builder = SceneBuilder(world)
    if dexsim_camera is not None:
        host_camera = ReviewCamera(
            builder, geometry, case, dexsim_camera, skip_body=skip_body
        )
    if cloth:
        builder.add_clothbody(
            name,
            GeometryDesc.mesh(vertices=points, triangles=faces),
            material=native_material(world, "towel_linen") if host_camera else None,
            particle_masses=masses,
            particle_radius=radius,
        )
    else:
        builder.add_fluid(
            name,
            points,
            density=997.05,
            particle_spacing=2 * radius,
            particle_radius=radius,
            render_mode=(
                FluidRenderMode.MESH_SURFACE
                if host_camera
                else FluidRenderMode.PARTICLES
            ),
            material=native_material(world, "water") if host_camera else None,
            **(
                {
                    "render_radius": radius * 1.3,
                    "mesh_surface": FluidMeshSurfaceRenderDesc(
                        gpu_enabled=True,
                        cell_size=radius,
                        max_res=192,
                        kernel_radius=radius * (2.5 if case == "soft_fluid_cup" else 4),
                        iso_density=0.55 if case == "soft_fluid_cup" else 0.37,
                        density_smooth_iters=0,
                        min_component_tris=0,
                        aabb_trim_fraction=0.0,
                        laplacian_iters=0,
                        laplacian_alpha=0.25,
                    ),
                }
                if host_camera
                else {}
            ),
        )
    if ball:
        pose = np.eye(4)
        pose[:3, 3] = (0.05, 0, 0.6)
        builder.add_sphere(
            "ball",
            0.03,
            pose=pose,
            physics=RigidBodyPhysicsDesc.dynamic(mass=0.05),
            material=native_material(world, "ball_finish") if host_camera else None,
        )
    if floating:
        pose = np.eye(4)
        pose[2, 3] = 0.064
        builder.add_cube(
            "float",
            (0.04, 0.04, 0.024),
            pose=pose,
            physics=RigidBodyPhysicsDesc.dynamic(mass=600 * 0.04 * 0.04 * 0.024),
        )
    scene = builder.finalize()
    try:
        handle = scene.get_particle_set(name)
        if host_camera:
            host_camera.bind(scene)
            dex_dir = out / "dexsim-camera"
            dex_dir.mkdir(parents=True, exist_ok=True)
        backend = get_newton_backend(world)
        native = backend.solver.sim
        if case == "tilt_pour":
            for _ in range(round(0.2 / source.dt)):
                world.update()
            native.settle(0.0)
            native.drive(
                "jug",
                angular_velocity=(0, math.radians(40), 0),
                pivot=(-0.031, 0, 0.174),
                duration=2.25,
            )
        if camera_checkout is not None:
            from alloy.camera import Camera, camera_scene, write_png

            eye, target, fov = VIEWS[case]
            render_scene = camera_scene(
                native,
                look=gate_look(camera_checkout, case),
                quality="full",
                device="cuda:0",
            )
            camera = Camera(
                "live-review",
                look_at=(eye, target),
                fov=fov,
                width=768,
                height=480,
                spp=128,
                backend="warp",
                denoise=camera_denoise,
            )
            camera_dir = out / "native-camera"
            camera_dir.mkdir(parents=True, exist_ok=True)
            camera_stride = max(1, round(0.04 / source.dt))
        times, frames, poses = [], [], []
        interval = max(1, round(0.02 / source.dt))
        for i in range(round(seconds / source.dt) + 1):
            if i:
                world.update()
            if camera is not None and i % camera_stride == 0:
                rgb = camera.render(render_scene, native.engine.state, seed=17).numpy()[
                    0
                ]
                write_png(camera_dir / f"{i // camera_stride:04d}.png", rgb)
            if i % interval == 0 or i == round(seconds / source.dt):
                if host_camera:
                    rigid = native.engine.state.body_q
                    rgb = host_camera.render(
                        rigid.numpy() if host_camera.handles else None
                    )
                    Image.fromarray(rgb).save(dex_dir / f"{len(times):04d}.png")
                times.append(i * source.dt)
                frames.append(handle.get_particle_positions().numpy().copy())
                if ball or floating:
                    poses.append(backend.state_0.body_q.numpy()[0].copy())
        out.mkdir(parents=True, exist_ok=True)
        tracks = {name + ".points": np.stack(frames)}
        if ball or floating:
            tracks[options["free_body"] + ".pos"] = np.asarray(poses)[:, :3]
        if cloth:
            tracks["faces"] = faces
        np.savez_compressed(out / "traj.npz", t=times, **tracks)
        metrics = {
            "health_ok": bool(native.check()["ok"]),
            "routes": {n: r["route"] for n, r in native.routes().items()},
            "particles": len(points),
        }
        p = frames[-1]
        if case == "cloth_on_ball":
            metrics.update(
                top_z=float(p[:, 2].max()),
                min_ball_gap_m=float(
                    (np.linalg.norm(p - [0, 0, 0.4], axis=1) - 0.2).min()
                ),
                below_equator=float((p[:, 2] < 0.4).mean()),
            )
        elif ball:
            metrics.update(ball_z=float(poses[-1][2]), sheet_min_z=float(p[:, 2].min()))
        elif floating:
            volume = native.liquid_volume("water")
            bottom = np.asarray(poses)[:, 2] - 0.012
            draft = (volume / 0.08**2 + 0.008 - bottom) / (1 - 0.04**2 / 0.08**2)
            metrics.update(
                mean_draft_m=float(draft[-15:].mean()),
                expected_draft_m=0.024 * 600 / 997.05,
            )
        elif case == "tilt_pour":
            metrics.update(
                fraction_in_cup=float(
                    (
                        (np.hypot(p[:, 0] - 0.009, p[:, 1]) < 0.035) & (p[:, 2] < 0.064)
                    ).mean()
                ),
                water_ml=native.liquid_volume("water") * 1e6,
            )
        else:
            metrics.update(
                fraction_in_cup=float(
                    ((np.hypot(p[:, 0], p[:, 1]) < 0.0388) & (p[:, 2] > 0.0015)).mean()
                ),
                level_mm=float(np.percentile(p[:, 2], 95) * 1000),
            )
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(metrics, flush=True)
        if (
            floating
            and abs(metrics["mean_draft_m"] / metrics["expected_draft_m"] - 1) > 0.15
        ):
            raise RuntimeError(
                "Mean draft differs from the upright Archimedes prediction by over 15%"
            )
        if not metrics["health_ok"] or not np.isfinite(frames).all():
            raise RuntimeError("Unhealthy or non-finite particle simulation")
    finally:
        if host_camera and hasattr(host_camera, "camera"):
            host_camera.close()
        scene.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--camera-checkout",
        type=Path,
        help="Capture live RGB with Alloy camera gate looks from this checkout",
    )
    parser.add_argument("--camera-denoise", choices=("oidn", "learned"))
    parser.add_argument(
        "--dexsim-camera",
        type=Path,
        metavar="ALLOY_CHECKOUT",
        help="Render live host geometry with DexSim OfflineRT and the reference camera framing",
    )
    args = parser.parse_args()
    simulate(
        args.case,
        args.out,
        camera_checkout=args.camera_checkout,
        camera_denoise=args.camera_denoise,
        dexsim_camera=args.dexsim_camera,
    )
