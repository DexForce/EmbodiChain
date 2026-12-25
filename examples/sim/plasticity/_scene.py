# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""A pair of specimens per arena, observed by the native viewer or an RGB camera."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch

from embodichain.lab.sim import (
    SimulationManager,
    SimulationManagerCfg,
    VisualMaterialCfg,
)
from embodichain.lab.sim.cfg import LightCfg, NewtonPhysicsCfg, VisualObjectCfg
from embodichain.lab.sim.objects import CableObject, DeformableObject
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.sim.shapes import CubeCfg, CylinderCfg
from embodichain.lab.visualization import VisualizationCfg

# Screen horizontal is perpendicular to the camera's XY viewing direction.
CENTERS = ((-0.132, -0.066), (0.132, 0.066))
FPS = 30
STEPS_PER_FRAME = 10


def material(plastic: bool) -> VisualMaterialCfg:
    """Use the same color convention in every comparison."""
    rgb = (0.98, 0.415, 0.14) if plastic else (0.17, 0.54, 0.83)
    return VisualMaterialCfg(base_color=[*rgb, 1.0], roughness=0.45)


def metal() -> VisualMaterialCfg:
    """Satin finish for the moving tools and specimen supports."""
    return VisualMaterialCfg(
        base_color=[0.64, 0.70, 0.76, 1.0], metallic=0.34, roughness=0.3
    )


def smooth(u: float) -> float:
    """One half-cosine stroke, clamped at either end."""
    return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, u)))


def fixture(
    sim: SimulationManager,
    name: str,
    position: tuple[float, float, float],
    shape: CubeCfg | CylinderCfg,
) -> None:
    """Display a fixture without adding contacts to the experiment."""
    if sim.has_native_renderer:
        sim.add_visual_object(VisualObjectCfg(uid=name, init_pos=position, shape=shape))


def simulation_config(
    *, dt: float, substeps: int, iterations: int, headless: bool, graph: bool = True
) -> SimulationManagerCfg:
    """Use the same two zero-gravity arenas for the lesson and the native viewer."""
    return SimulationManagerCfg(
        device="cuda:0",
        num_envs=2,
        arena_space=2.0,
        headless=headless,
        visualization=VisualizationCfg(),
        enable_ground_plane=False,
        enable_entity_gizmo=False,
        robot_ik_gizmo=None,
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=dt,
            num_substeps=substeps,
            gravity=(0.0, 0.0, 0.0),
            use_cuda_graph=graph,
            solver_cfg={
                "solver_type": "dexuni",
                "vbd_options": {
                    "iterations": iterations,
                    "particle_enable_self_contact": False,
                    "particle_enable_tile_solve": False,
                    "particle_enable_multilevel_correction": False,
                },
            },
        ),
    )


@contextmanager
def simulation(
    description: str, *, dt: float, substeps: int, iterations: int, table_z: float
) -> Iterator[tuple[SimulationManager, Path | None]]:
    """Create two replicas using EmbodiChain's default renderer selection."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--video", type=Path, help="Record arena 0 to an MP4 without opening a window."
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run physics only unless --video is given.",
    )
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.video is not None and args.video.suffix.lower() != ".mp4":
        parser.error("--video requires an .mp4 path")
    if sys.platform.startswith("linux") and not (
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    ):
        if args.video is not None:
            os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
        elif not args.headless:
            parser.error("No display detected. Use --video output.mp4 or --headless.")

    cfg = simulation_config(
        dt=dt,
        substeps=substeps,
        iterations=iterations,
        headless=args.headless or args.video is not None,
        graph=args.graph,
    )
    with SimulationManager(
        cfg, requires_native_renderer=not cfg.headless or args.video is not None
    ) as sim:
        if sim.has_native_renderer:
            sim.add_light(
                LightCfg(
                    uid="key",
                    light_type="direction",
                    direction=(0.82, 0.42, -0.55),
                    intensity=4.0,
                )
            )
            fixture(
                sim,
                "table",
                (0.0, 0.0, table_z - 0.01),
                CubeCfg(
                    size=(1.98, 3.8, 0.02),
                    visual_material=VisualMaterialCfg(
                        base_color=[0.69, 0.73, 0.76, 1.0], roughness=0.74
                    ),
                ),
            )
        yield sim, args.video


def compare(
    sim: SimulationManager,
    video: Path | None,
    *,
    target: tuple[float, float, float],
    elevation: float,
    focal: float,
    steps: int,
    drive: Callable[[int], None],
    measure: Callable[[], torch.Tensor],
    specimen: DeformableObject | CableObject,
    unit: str,
) -> None:
    """Load and release both materials, then reset one specimen in arena 0.

    The measurement has one row per material and one column per arena.
    Each video frame reads the live scene after ten manager steps.
    """
    eye = (target[0] + 0.5, target[1] - 1.0, target[2] + elevation)
    up = (0.0, 0.0, 1.0)
    camera = None
    if video is not None:
        camera = sim.add_sensor(
            CameraCfg(
                uid="comparison",
                width=1280,
                height=720,
                intrinsics=(focal, focal, 640.0, 360.0),
                near=0.02,
                far=5.0,
                extrinsics=CameraCfg.ExtrinsicsCfg(eye=eye, target=target, up=up),
            )
        )
    sim.prepare()
    window = not sim.sim_config.headless
    if window:
        if not sim.open_window():
            raise RuntimeError("Cannot open the viewer. Try --video output.mp4.")
        sim.viewer.set_look_at(
            eye=np.asarray(eye), look_at=np.asarray(target), up=np.asarray(up)
        )
    with ExitStack() as stack:
        if video is not None:
            import imageio.v2 as imageio

            video.parent.mkdir(parents=True, exist_ok=True)
            writer = stack.enter_context(
                imageio.get_writer(video, fps=FPS, codec="libx264", quality=9)
            )

        def show(count: int = 1) -> None:
            if camera is not None:
                with sim.render_frame():
                    sim.sync_render_state()
                    # Refresh the temporal history at each stationary pose.
                    for _ in range(8 if count > 1 else 1):
                        sim.render_camera_group(camera.group_ids)
                    camera.update(fetch_only=True)
                rgb = camera.get_data()["color"][0, ..., :3].cpu().numpy()
                for _ in range(count):
                    writer.append_data(rgb)
            elif window:
                sim.sync_render_state()
                time.sleep(count / FPS)

        initial = measure().clone()
        show(FPS // 2)
        for step in range(1, steps + 1):
            drive(step)
            sim.update(step=1, render_final_step=False)
            if step % STEPS_PER_FRAME == 0:
                if window and not sim.is_viewer_open:
                    return
                show()
        residual = measure().clone()
        if not torch.isfinite(residual).all():
            raise RuntimeError("Non-finite specimen measurement.")
        if torch.any(residual[1].abs() <= residual[0].abs()):
            raise RuntimeError(
                "Expected more residual deformation in the plastic specimen."
            )
        print(
            f"Elastic / plastic after unloading ({unit}), arenas 0 and 1:",
            residual.tolist(),
        )
        show(FPS)
        clock = sim.simulation_time
        specimen.reset(env_ids=[0])
        expected = residual.clone()
        expected[1, 0] = initial[1, 0]
        restored = measure()
        torch.testing.assert_close(restored, expected, rtol=0, atol=1.0e-4)
        if sim.simulation_time != clock:
            raise RuntimeError("Reset advanced the simulation clock.")
        print(
            f"After resetting only {specimen.uid} in arena 0 ({unit}):",
            restored.tolist(),
        )
        show(FPS)
