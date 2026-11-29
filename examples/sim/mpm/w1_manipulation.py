# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Run W1 V030 rice pouring, bread cutting, sand scooping or dough rolling."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
import xml.etree.ElementTree as ET

import dexsim
from dexsim.engine.newton_physics import NewtonCfg
import numpy as np

from embodichain.data import get_data_path
from embodichain.lab.sim.cfg.deformable import (
    MaterialPointModelCfg,
    VolumeDeformableObjectCfg,
)
from embodichain.lab.sim.spawn.descriptors import material_point_desc_from_cfg

__all__ = ["main"]

_TASKS = ("pour_rice", "cut_bread", "scoop_sand", "roll_dough")
_BODY = "DexforceW1V030/w1/robot.urdf"
_STUDIO = "DemoStudio/demo_studio/visual/room.glb"
_CAPTURE_FRAMES = {
    "pour_rice": (60, 500, 535, 960),
    "cut_bread": (60, 500, 1000, 1200),
    "scoop_sand": (60, 252, 474, 660),
    "roll_dough": (60, 160, 320, 420),
}
_MATERIALS = {
    "pour_rice": ("rice", (0.92, 0.79, 0.58)),
    "scoop_sand": ("material", (0.80, 0.51, 0.23)),
    "roll_dough": ("material", (0.92, 0.72, 0.41)),
}


def _example_dir(path: Path | None) -> Path:
    if path is None and os.environ.get("DEXSIM_EXAMPLES"):
        path = Path(os.environ["DEXSIM_EXAMPLES"])
    if path is None:
        for parent in Path(dexsim.__file__).resolve().parents:
            candidate = parent / "examples/python/physics/multiphys"
            if (candidate / "dexuni_mjmpm_w1_utils.py").is_file():
                path = candidate
                break
    if path is None or not (path / "dexuni_mjmpm_w1_utils.py").is_file():
        raise FileNotFoundError(
            "Set --dexsim-examples to the matching SDK's "
            "examples/python/physics/multiphys directory."
        )
    return path.resolve()


def _compose_robot(directory: Path, gripper_urdf: Path) -> Path:
    """Mount the reference parallel grippers on EmbodiChain's published body."""
    body = Path(get_data_path(_BODY)).resolve()
    template = gripper_urdf.resolve()
    document = ET.parse(body)
    robot = document.getroot()
    grippers = ET.parse(template).getroot()
    existing = {link.attrib["name"] for link in robot.findall("link")}
    joints = grippers.findall("joint")
    children: dict[str, list[str]] = {}
    for joint in joints:
        parent = joint.find("parent").attrib["link"]
        children.setdefault(parent, []).append(joint.find("child").attrib["link"])
    attached: set[str] = set()
    pending = ["left_hand_base", "right_hand_base"]
    while pending:
        link = pending.pop()
        if link not in attached:
            attached.add(link)
            pending.extend(children.get(link, ()))
    gripper_joints = [j for j in joints if j.find("child").attrib["link"] in attached]
    gripper_links = [
        link for link in grippers.findall("link") if link.attrib["name"] in attached
    ]
    if {
        link.attrib["name"] for link in gripper_links
    } != attached or attached & existing:
        raise ValueError("Reference gripper topology does not match the V030 body.")
    if any(
        j.find("parent").attrib["link"] not in (existing | attached)
        for j in gripper_joints
    ):
        raise ValueError("A reference gripper has no mount on the V030 body.")

    for group, source, links in (
        ("body", body.parent, robot.findall("link")),
        ("grippers", template.parent, gripper_links),
    ):
        (directory / group).symlink_to(source, target_is_directory=True)
        for link in links:
            for mesh in link.findall(".//mesh"):
                filename = Path(mesh.attrib["filename"])
                if filename.is_absolute() or ".." in filename.parts:
                    raise ValueError(
                        f"Expected a relative W1 mesh path, got {filename}"
                    )
                mesh.set("filename", str(Path(group) / filename))
    robot.extend([*gripper_links, *gripper_joints])
    path = directory / "w1_030_mpm.urdf"
    document.write(path, encoding="unicode")
    return path


def _outcome(task: str, demo: Any) -> dict[str, Any]:
    """Run the task's physical assertions and return its measured outcome."""
    demo.test_final()
    if task == "pour_rice":
        cup, pot, spill = map(float, demo.rice_locations())
        if demo.args.coupling == "two_way" and (pot < 0.95 or spill > 0.02):
            raise RuntimeError(
                f"Rice delivery failed with {pot:.1%} in the pot and {spill:.1%} spilled."
            )
        full = np.mean(demo.finger_load["full"])
        empty = np.mean(demo.finger_load["empty"])
        return {
            "cup_fraction": cup,
            "pot_fraction": pot,
            "spilled_fraction": spill,
            "finger_load_delta_n": float(full - empty),
            "rice_weight_n": float(demo.rice_mass * 9.81),
        }
    if task == "cut_bread":
        _, counts = demo.cut.cohesion.components()
        return {
            "piece_samples": sorted(counts.tolist()),
            "piece_count_stages": sorted(demo.observed_piece_counts),
            "mass_kg": float(demo.bread_mass()),
        }
    return demo.measurements()


class _MaterialPointBuilder:
    """Apply the shared material-point model compiler to the SDK fixtures."""

    def __init__(self, builder: dexsim.spawn.SceneBuilder) -> None:
        self.builder = builder

    def __getattr__(self, name: str) -> Any:
        return getattr(self.builder, name)

    def add_mpm(self, desc: dexsim.spawn.MPMDesc) -> dexsim.spawn.MPMDesc:
        model = MaterialPointModelCfg(
            sampling={"kind": "points", "points": desc.positions},
            physics={"particle_masses": desc.particle_masses, **asdict(desc.physics)},
        )
        cfg = VolumeDeformableObjectCfg(
            uid=desc.name,
            model=model,
            init_local_pose=desc.pose,
            particle_radius=desc.particle_radius,
        )
        native, _ = material_point_desc_from_cfg(cfg, per_env=desc.per_env)
        return self.builder.add_mpm(
            replace(
                desc,
                positions=native.positions,
                physics=native.physics,
                particle_masses=native.particle_masses,
                particle_radius=native.particle_radius,
            )
        )


def _render_material(example: type, task: str) -> type:
    """Add the shared studio and the task's native material appearance."""
    if task == "cut_bread":
        from ._w1_bread_skin import textured_bread_example

        example = textured_bread_example(example)

    class WithStudio(example):
        def build_task(self, builder: Any) -> None:
            super().build_task(_MaterialPointBuilder(builder))
            if self.world.get_renderer_type() == dexsim.types.Renderer.NORENDER:
                return
            builder.add_mesh("demo_studio", get_data_path(_STUDIO), per_env=False)
            ground = next(obj for obj in builder.mesh_objects if obj.name == "ground")
            ground.renders.clear()
            for name, eye, intensity, color, size in (
                ("key", (0.82, -0.68, 1.90), 55.0, (1.0, 0.97, 0.93), (1.05, 0.80)),
                ("fill", (0.95, 0.64, 1.65), 19.0, (0.92, 0.96, 1.0), (0.80, 0.65)),
            ):
                pose = np.eye(4, dtype=np.float32)
                pose[:3, 3] = eye
                direction = np.array((0.48, -0.21, 0.87)) - pose[:3, 3]
                builder.add_light(
                    dexsim.spawn.LightDesc(
                        name=f"studio_{name}",
                        light_type="rect",
                        pose=pose,
                        direction=tuple(direction / np.linalg.norm(direction)),
                        rect_size=size,
                        intensity=intensity,
                        color=color,
                        per_env=False,
                    )
                )
            if task == "cut_bread":
                return
            name, color = _MATERIALS[task]
            desc = next(
                (item for item in builder.particle_sets if item.name == name), None
            )
            if (
                desc is None
                or desc.render_material is not None
                or desc.render_mode.value != "particles"
            ):
                return
            material = self.world.get_env().create_pbr_material(f"{task}_surface")
            desc.render_material = material.get_inst()
            desc.render_material.set_pbr_param("baseColor", *color)
            desc.render_material.set_pbr_param("roughness", 0.85)
            if task == "roll_dough":
                desc.render_mode = dexsim.spawn.MPMRenderMode.MESH_SURFACE
                desc.mesh_surface.cell_size = 0.0035
                desc.mesh_surface.kernel_radius = 0.007

    return WithStudio


def _camera(demo: Any, task: str) -> Any:
    target = (0.49, -0.14, 0.91) if task == "scoop_sand" else (0.45, -0.18, 0.95)
    camera = demo.scene.add_camera(
        dexsim.spawn.CameraDesc(
            "validation_camera",
            width=960,
            height=540,
            headless=True,
            view_flags=dexsim.render.ViewFlags.ALL,
            near=0.02,
            far=8.0,
        )
    )
    camera.look_at((1.09, -0.67, 1.48), target, (0.0, 0.0, 1.0))
    camera.open_camera()
    return camera


def _capture(demo: Any, camera: Any, directory: Path) -> None:
    from PIL import Image

    if demo.scene.sync_render_state() < 0:
        raise RuntimeError("Could not publish the current render state.")
    camera.render()
    rgb = np.asarray(camera.get_rgb_map())
    if rgb.shape[:2] != (540, 960) or rgb.ndim != 3 or rgb.shape[2] < 3:
        raise RuntimeError(f"OfflineRT returned an invalid RGB frame: {rgb.shape}.")
    Image.fromarray(rgb[..., :3].astype(np.uint8)).save(
        directory / f"{demo.frame:04d}.png"
    )


def _run(task: str, example: type, args: argparse.Namespace) -> None:
    config = dexsim.WorldConfig()
    config.use_default_physics = False
    config.open_windows = not args.headless
    example.configure_rendering(config, args)
    if args.snapshots is not None:
        config.raytrace_config.spp = 16
        mode = dexsim.types.RTRenderMode
        window_mode = mode.DLSS_RR if args.dlss and not args.headless else mode.RAW
        config.set_rt_render_modes(window=window_mode, offscreen=mode.OPTIX_DENOISE)
    if (
        args.headless
        and args.snapshots is None
        and task not in ("cut_bread", "pour_rice")
    ):
        config.renderer = dexsim.types.Renderer.NORENDER
    solver_cfg = example.solver_cfg(args)
    solver_cfg.mujoco_options = dict(
        solver_cfg.mujoco_options or {}, use_mujoco_cpu=False
    )
    config.newton_cfg = NewtonCfg(
        device=args.device,
        dt=1 / 60,
        num_substeps=args.substeps,
        collision_pipeline_cfg=None,
        solver_cfg=solver_cfg,
    )
    config.newton_cfg.use_cuda_graph = not args.no_cuda_graph
    world = dexsim.World(config)
    world.set_manual_update(True)
    demo = _render_material(example, task)(world, args)
    try:
        if world.get_renderer_type() != dexsim.types.Renderer.NORENDER:
            demo.scene.set_environment_light_emission([0.94, 0.96, 1.0])
            demo.scene.set_environment_light_intensity(32.0)
        camera = None
        if args.snapshots:
            args.snapshots.mkdir(parents=True, exist_ok=True)
            camera = _camera(demo, task)
        started = time.perf_counter()

        def after_step() -> None:
            demo.test_post_step()
            capture = camera is not None and demo.frame in _CAPTURE_FRAMES[task]
            if task == "cut_bread" and (capture or not args.headless):
                demo.publish_bread_skin()
            if capture:
                _capture(demo, camera, args.snapshots)
            if args.real_time:
                time.sleep(max(0.0, demo.sim_time - (time.perf_counter() - started)))

        def final_acceptance() -> dict[str, Any]:
            return _outcome(task, demo)

        phases = []
        if args.reference_script:
            for _ in range(args.steps):
                if not args.headless and not world.is_window_initialized():
                    break
                demo.step()
                after_step()
            result = (
                final_acceptance() if demo.frame >= demo.minimum_task_frames else {}
            )
        else:
            from ._w1_program import run_task_program

            phases, result = run_task_program(demo, task, after_step, final_acceptance)
        features = demo.scene.get_solver_diagnostics()["features"]
        if features["backend"] != "mjmpm" or not features["mujoco_solve_enabled"]:
            raise RuntimeError(f"Expected dynamic MJMPM, got {features}.")
        if features["two_way_coupling_enabled"] != (args.coupling == "two_way"):
            raise RuntimeError(f"Unexpected MJMPM coupling: {features}.")
        complete = demo.frame >= demo.minimum_task_frames and (
            args.reference_script or demo.frame == args.steps
        )
        if args.verify_reset:
            if not complete:
                raise RuntimeError(
                    "Bread reset qualification requires a full cutting run."
                )
            result["verified_arena_resets"] = demo.verify_bread_reset()
        print(
            json.dumps(
                {
                    "task": task,
                    "robot": _BODY,
                    "dexsim_sdk": dexsim.__version__,
                    "solver": features["backend"],
                    "rigid_backend": "mjwarp",
                    "coupling": args.coupling,
                    "frames": demo.frame,
                    "execution": (
                        "reference_script" if args.reference_script else "task_program"
                    ),
                    "completed_phases": phases,
                    "validated": complete and args.coupling == "two_way",
                    **result,
                },
                allow_nan=False,
            ),
            flush=True,
        )
    finally:
        demo.scene.close()


def main() -> None:
    """Select one of the four W1 V030 expert tasks and run its acceptance checks."""
    bootstrap = argparse.ArgumentParser(description=__doc__, add_help=False)
    bootstrap.add_argument("task", choices=_TASKS, nargs="?")
    bootstrap.add_argument("--dexsim-examples", type=Path)
    bootstrap.add_argument(
        "-h", "--help", action="store_true", help="Show task options."
    )
    selected, trailing = bootstrap.parse_known_args()
    if selected.task is None:
        if selected.help:
            bootstrap.print_help()
            return
        bootstrap.error("Select a W1 task.")
    directory = _example_dir(selected.dexsim_examples)
    sys.path.insert(0, str(directory))
    try:
        reference = importlib.import_module("dexuni_mjmpm_w1_utils")
        if selected.task in ("scoop_sand", "roll_dough"):
            from ._w1_manipulation_tools import tool_example

            example = tool_example(reference, selected.task)
        else:
            module = (
                "demo_dexuni_mjmpm_w1_rice_cooker"
                if selected.task == "pour_rice"
                else "demo_dexuni_mjmpm_w1_bread_three_pieces"
            )
            example = importlib.import_module(module).Example
        parser = example.create_parser()
        parser.prog = f"{bootstrap.prog} {selected.task}"
        parser.add_argument(
            "--gripper-urdf",
            type=Path,
            help="Local copy of the DexSim reference gripper source.",
        )
        parser.add_argument(
            "--snapshots",
            type=Path,
            help="Write OfflineRT PNGs at the task checkpoints.",
        )
        parser.add_argument(
            "--reference-script",
            action="store_true",
            help="Run the original calibrated loop for comparison.",
        )
        parser.add_argument(
            "--verify-reset",
            action="store_true",
            help="Restore and check the native material and cut history after both cuts.",
        )
        args = parser.parse_args(["--help"] if selected.help else trailing)
        if args.w1_urdf is not None:
            parser.error(
                "The W1 body is resolved from EmbodiChain's V030 asset catalog."
            )
        if (
            args.steps < 1
            or args.iterations < 1
            or args.substeps < 2
            or args.substeps % 2
        ):
            parser.error(
                "Use positive steps and iterations and an even substep count of at least two."
            )
        if selected.task != "pour_rice" and args.coupling != "two_way":
            parser.error("The one-way control is supported by the rice task.")
        if args.verify_reset and selected.task != "cut_bread":
            parser.error("Reset qualification is available for the two-cut bread task.")
        if args.gripper_urdf is None:
            driver = importlib.import_module("dexuni_w1_two_way_utils")
            args.gripper_urdf = driver.download_assets() / "w1_v030/robot.urdf"
        with tempfile.TemporaryDirectory(prefix="embodichain_w1_mpm_") as temp:
            args.w1_urdf = _compose_robot(Path(temp), args.gripper_urdf)
            _run(selected.task, example, args)
    finally:
        sys.path.pop(0)


if __name__ == "__main__":
    main()
