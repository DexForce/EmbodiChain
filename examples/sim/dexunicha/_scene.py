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

"""Shared single-Arena DexUniCHA setup for the two examples."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import fields
import os
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING

import numpy as np

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    LightCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    SurfaceDeformablePhysicsCfg,
)
from embodichain.lab.visualization import VisualizationCfg
from embodichain.utils import configclass

if TYPE_CHECKING:
    from dexsim import WorldConfig

DT = 1 / 60


@configclass
class _GiftBagRenderCfg(RenderCfg):
    """Enable normal correction before the W1 ray tracer is created."""

    def apply_to_dexsim_config(self, world_config: WorldConfig) -> None:
        """Correct specular normals on the folded, two-sided film."""
        super().apply_to_dexsim_config(world_config)
        world_config.raytrace_config.specular_normal_correction = True


def simulation(
    *,
    headless: bool,
    visualization: VisualizationCfg,
    graph: bool,
    video: Path | None,
    gift: bool = False,
) -> SimulationManager:
    """Build one CUDA scene with full-surface rigid/cloth contacts."""
    from dexsim.engine import newton_physics

    if not hasattr(newton_physics, "DexUniCHASolverCfg") or not any(
        field.name == "newton_cha" for field in fields(SurfaceDeformablePhysicsCfg)
    ):
        raise RuntimeError(
            "These examples require DexSim's DexUniCHA solver and "
            "EmbodiChain's newton_cha cloth material support."
        )
    headless = headless or video is not None or visualization.backend != "none"
    if (
        sys.platform.startswith("linux")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        if video is not None or visualization.backend == "dexsim-web":
            os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
        elif not headless and not os.environ.get("SDL_VIDEODRIVER"):
            raise RuntimeError(
                "No display detected. Use --viser, --web, --headless or --video output.mp4."
            )
    physics = NewtonPhysicsCfg(
        device="cuda:0",
        physics_dt=DT,
        num_substeps=8 if gift else 4,
        use_cuda_graph=graph,
        solver_cfg={
            "solver_type": "dexuni",
            "kernel": "cha",
            "cha_options": {
                "nonlinear_iterations": 4,
                "linear_iterations": 55 if gift else 30,
                "self_collision_radius": 0.0013,
                "self_collision_edge_face_stiffness": 0.1,
                "soft_contact_ke": 18000.0,
                "soft_contact_kd": 7.0,
                "soft_contact_mu": 4.0 if gift else 0.5,
            },
        },
        collision_cfg={
            "enable_rigid_soft_full_surface_contact": True,
            "rigid_contact_max": 8192,
            "soft_contact_margin": 0.003,
            "soft_contact_max": 131072 if gift else 16384,
        },
    )
    native = not headless or video is not None or visualization.backend == "dexsim-web"
    renderer = "rt" if native else "no-render"
    render_cfg = (
        _GiftBagRenderCfg(renderer="rt", max_bounces=16)
        if gift and renderer == "rt"
        else RenderCfg(renderer=renderer)
    )
    return SimulationManager(
        SimulationManagerCfg(
            physics_cfg=physics,
            headless=headless,
            visualization=visualization,
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            robot_ik_gizmo=None,
            render_cfg=render_cfg,
        )
    )


def frames(
    sim: SimulationManager,
    steps: int,
    video: Path | None,
    *,
    eye: tuple[float, float, float],
    focus: tuple[float, float, float],
    focal: float,
) -> Iterator[int]:
    """Yield the prepared state at frame zero, then advance physics at 60 Hz."""
    window = not sim.sim_config.headless
    browser = sim.sim_config.visualization.backend != "none"
    if sim.has_native_renderer:
        sim.add_light(
            LightCfg(
                uid="key",
                light_type="direction",
                direction=(-0.5, 0.35, -1),
                intensity=3.0,
            )
        )
        sim.add_light(
            LightCfg(
                uid="fill",
                light_type="direction",
                direction=(0.4, -0.5, -0.6),
                intensity=1.5,
            )
        )
    if video is not None:
        from embodichain.lab.sim.sensors import CameraCfg
        import imageio.v2 as imageio

        camera = sim.add_sensor(
            CameraCfg(
                uid="preview",
                width=1280,
                height=720,
                near=0.02,
                far=15.0,
                intrinsics=(focal, focal, 640.0, 360.0),
                enable_color=True,
                enable_depth=False,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=eye, target=focus, up=(0.0, 0.0, 1.0)
                ),
            )
        )
    sim.prepare()
    if sim.spawn_result.get_solver_diagnostics()["kernel"] != "cha":
        raise RuntimeError("Expected the DexUniCHA kernel.")
    if window:
        sim.open_window()
        sim.viewer.set_look_at(
            eye=np.asarray(eye), look_at=np.asarray(focus), up=np.array([0.0, 0.0, 1.0])
        )
    # Allow scene-specific material bindings before warming the camera history.
    yield 0
    with ExitStack() as stack:
        if video is not None:
            video.parent.mkdir(exist_ok=True, parents=True)
            writer = stack.enter_context(
                imageio.get_writer(video, fps=30, codec="libx264", quality=8)
            )
            for _ in range(8):
                sim.render_camera_group([camera.group_id])
        for frame in range(1, steps + 1):
            start = time.monotonic()
            # Recorded frames publish browser updates inside render_frame below.
            sim.update(step=1, render_final_step=window or (browser and video is None))
            if video is not None and (frame % 2 == 0 or frame == steps):
                with sim.render_frame():
                    sim.render_camera_group([camera.group_id])
                    camera.update(fetch_only=True)
                writer.append_data(camera.get_data()["color"][0, ..., :3].cpu().numpy())
            yield frame
            if window and not sim.is_viewer_open:
                return
            if window or browser:
                time.sleep(max(0.0, DT - (time.monotonic() - start)))
