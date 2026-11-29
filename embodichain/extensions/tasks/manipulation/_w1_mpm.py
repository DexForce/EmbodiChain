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

"""Native workbench lifecycle for the four calibrated W1 V030 tasks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import TYPE_CHECKING, Any
import xml.etree.ElementTree as ET

import numpy as np
import gymnasium as gym
import torch
from tensordict import TensorDict, TensorDictBase

from embodichain.data import get_data_path
from embodichain.lab.gym.envs import BaseEnv, DemoSegment, EmbodiedEnvCfg
from embodichain.lab.gym.envs.types import ControllerAction
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg
from embodichain.lab.sim.profiler import Profiler
from embodichain.lab.sim.cfg.deformable import (
    MaterialPointModelCfg,
    VolumeDeformableObjectCfg,
)
from embodichain.lab.sim.spawn.descriptors import material_point_desc_from_cfg

if TYPE_CHECKING:
    import dexsim

__all__: list[str] = []

_BODY = "DexforceW1V030/w1/robot.urdf"
_STUDIO = "DemoStudio/demo_studio/visual/room.glb"
_MATERIALS = {
    "pour_rice": ("rice", (0.92, 0.79, 0.58)),
    "scoop_sand": ("material", (0.80, 0.51, 0.23)),
    "roll_dough": ("material", (0.92, 0.72, 0.41)),
}


def _example_dir(path: Path | None) -> Path:
    import dexsim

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


def _compose_robot(directory: Path, gripper_urdf: Path, body: Path) -> Path:
    """Mount the reference parallel grippers on EmbodiChain's published body."""
    body = body.resolve()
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
    import dexsim

    if task == "cut_bread":
        from ._w1_mpm_bread import with_bread_skin

        example = with_bread_skin(example)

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


_TASK_HISTORY = {
    "pour_rice": ("cup_in_grip", "cup_fill", "finger_load", "peak_grain"),
    "cut_bread": (
        "cut_history",
        "observed_piece_counts",
        "heights",
        "metrics",
        "peak_speed",
        "minimum_blade_clearance",
        "minimum_grip_clearance",
    ),
    "scoop_sand": ("peak_lifted",),
    "roll_dough": ("axle_angles",),
}


class _NativeWorkbench:
    """Own the finalized DexSim scene behind the standard Gym lifecycle."""

    def __init__(self, cfg: SimulationManagerCfg, task: str, body: str | Path) -> None:
        self.sim_config = cfg
        self.device = torch.device(cfg.device)
        self.profiler = Profiler(cfg.profiler, self.device)
        self.task = task
        self.body = Path(body)
        self.demo = None
        self._camera = None
        self._assets = tempfile.TemporaryDirectory(prefix="embodichain_w1_mpm_")

    def prepare(self) -> None:
        """Calibrate and finalize one native scene before binding the environment."""
        if self.demo is not None:
            return
        import dexsim
        from dexsim.engine.newton_physics import NewtonCfg

        physics = self.sim_config.physics_cfg
        directory = _example_dir(None)
        sys.path.insert(0, str(directory))
        try:
            reference = importlib.import_module("dexuni_mjmpm_w1_utils")
            if self.task in ("scoop_sand", "roll_dough"):
                from ._w1_mpm_tools import tool_example

                example = tool_example(reference, self.task)
            else:
                module = (
                    "demo_dexuni_mjmpm_w1_rice_cooker"
                    if self.task == "pour_rice"
                    else "demo_dexuni_mjmpm_w1_bread_three_pieces"
                )
                example = importlib.import_module(module).Example
            args = example.create_parser().parse_args([])
            reference_gripper = os.getenv("DEXSIM_W1_MJMPM_GRIPPER_URDF")
            if reference_gripper:
                gripper = Path(reference_gripper)
            else:
                driver = importlib.import_module("dexuni_w1_two_way_utils")
                gripper = driver.download_assets() / "w1_v030/robot.urdf"
            args.w1_urdf = _compose_robot(Path(self._assets.name), gripper, self.body)
            args.device = str(physics.device)
            args.substeps = int(physics.num_substeps)
            args.headless = True  # BaseEnv opens the viewer after preparation.
            args.coupling = "two_way"
            native = dexsim.WorldConfig()
            example.configure_rendering(native, args)
            self.sim_config.render_cfg.apply_to_dexsim_config(native)
            native.use_default_physics = False
            native.open_windows = False
            solver = example.solver_cfg(args)
            solver.mujoco_options = dict(
                solver.mujoco_options or {}, use_mujoco_cpu=False
            )
            native.newton_cfg = NewtonCfg(
                device=args.device,
                dt=physics.physics_dt,
                num_substeps=args.substeps,
                collision_pipeline_cfg=None,
                solver_cfg=solver,
            )
            native.newton_cfg.use_cuda_graph = not args.no_cuda_graph
            world = dexsim.World(native)
            world.set_manual_update(True)
            self.demo = _render_material(example, self.task)(world, args)
        finally:
            sys.path.pop(0)
        features = self.demo.scene.get_solver_diagnostics()["features"]
        if (
            features["backend"] != "mjmpm"
            or not features["mujoco_solve_enabled"]
            or not features["two_way_coupling_enabled"]
        ):
            raise RuntimeError(f"Expected two-way MJWarp and MPM, got {features}.")
        if world.get_renderer_type() != dexsim.types.Renderer.NORENDER:
            self.demo.scene.set_environment_light_emission([0.94, 0.96, 1.0])
            self.demo.scene.set_environment_light_intensity(32.0)
        self._initial_ik = self.demo.ik_q.numpy().copy()
        self._history = {
            name: deepcopy(getattr(self.demo, name))
            for name in (*_TASK_HISTORY[self.task], "peak_free_tcp_error")
        }

    @property
    def simulation_time(self) -> float:
        return float(self.demo.scene.get_solver_diagnostics()["sim_time"])

    def reset_objects_state(
        self, *, env_ids, excluded_uids, excluded_sensor_uids
    ) -> None:
        """Restore the arena and the task-owned evidence for its next episode."""
        import warp as wp

        if list(env_ids) != [0] or excluded_uids or excluded_sensor_uids:
            raise ValueError(
                "The calibrated W1 workbench resets as one complete arena."
            )
        demo = self.demo
        reset_drive = demo.control.prepare_episode_reset(
            tuple(range(len(demo.scene.arenas)))
        )
        demo.scene.reset(reset_clock=False)
        # Scene.reset restores the Newton model while this control owns its
        # interpolation endpoints and capture checkpoint.
        with wp.ScopedDevice(demo.args.device):
            wp.synchronize_device(demo.args.device)
            reset_drive()
            demo.ik_q.assign(self._initial_ik)
            if self.task == "cut_bread":
                demo.restore_bread_history()
            wp.synchronize_device(demo.args.device)
        for name, initial in self._history.items():
            setattr(demo, name, deepcopy(initial))
        demo.frame = 0
        demo.sim_time = 0.0
        if self.task == "cut_bread":
            demo.publish_bread_skin()

    def open_viewer(self) -> None:
        world = self.demo.world
        if not world.is_window_initialized():
            world.open_window()
        eye, target, up = self._camera_pose()
        world.get_windows().set_look_at(eye=eye, look_at=target, up=up)
        self.demo.scene.sync_render_state()

    def _camera_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        target = (
            (0.49, -0.14, 0.91) if self.task == "scoop_sand" else (0.45, -0.18, 0.95)
        )
        return (
            np.array((1.09, -0.67, 1.48)),
            np.array(target),
            np.array((0.0, 0.0, 1.0)),
        )

    def render_rgb(self) -> np.ndarray:
        """Read a native studio camera without advancing physics."""
        import dexsim

        demo = self.demo
        if demo.world.get_renderer_type() == dexsim.types.Renderer.NORENDER:
            raise RuntimeError("An RGB array requires a native DexSim renderer.")
        if self._camera is None:
            self._camera = demo.scene.add_camera(
                dexsim.spawn.CameraDesc(
                    "workbench_camera",
                    width=960,
                    height=540,
                    headless=True,
                    view_flags=dexsim.render.ViewFlags.ALL,
                    near=0.02,
                    far=8.0,
                )
            )
            self._camera.look_at(*self._camera_pose())
            self._camera.open_camera()
        if self.task == "cut_bread":
            demo.publish_bread_skin()
        if demo.scene.sync_render_state() < 0:
            raise RuntimeError("The workbench render state could not be published.")
        self._camera.render()
        rgb = np.asarray(self._camera.get_rgb_map())
        if rgb.ndim != 3 or rgb.shape[:2] != (540, 960) or rgb.shape[2] < 3:
            raise RuntimeError(f"Unexpected native camera frame {rgb.shape}.")
        return np.array(rgb[..., :3], dtype=np.uint8, copy=True, order="C")

    def capture_visualization_safely(self, *, force: bool = False) -> None:
        if not self.sim_config.headless:
            self.demo.scene.sync_render_state()

    def render_frame(self, *, force_visualization: bool = False):
        if force_visualization:
            self.capture_visualization_safely(force=True)
        return nullcontext()

    def wait_for_input(self) -> str:
        return input().strip()

    def destroy(self, *, exit_process: bool | None = None) -> None:
        try:
            self._camera = None
            if self.demo is not None:
                demo, self.demo = self.demo, None
                demo.scene.close()
        finally:
            self._assets.cleanup()


class _W1MPMEnv(BaseEnv):
    """Execute a calibrated Task Program through the registered Gym task."""

    task: str
    metadata = {"render_modes": ["rgb_array"]}
    _program_adapter: Any = None

    def __init__(
        self,
        cfg: EmbodiedEnvCfg,
        *,
        task_program_adapter_factory: Any,
        render_mode: str | None = None,
    ) -> None:
        self._program_factory = task_program_adapter_factory
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"Unsupported W1 workbench render mode {render_mode!r}.")
        self.render_mode = render_mode
        self._tcp_samples: np.ndarray | None = None
        self._accepted = False
        physics = cfg.sim_cfg.physics_cfg
        if not isinstance(physics, NewtonPhysicsCfg):
            raise ValueError("The calibrated W1 workbench requires Newton physics.")
        if (
            cfg.num_envs != 1
            or cfg.sim_steps_per_control != 1
            or not np.isclose(physics.physics_dt, 1 / 60)
        ):
            raise ValueError("The calibrated W1 workbench uses one arena at 60 Hz.")
        if cfg.sim_cfg.visualization.backend != "none" or cfg.sim_cfg.web:
            raise ValueError(
                "The calibrated W1 workbench uses the native DexSim viewer."
            )
        if self.task == "cut_bread" and cfg.sim_cfg.render_cfg.renderer == "no-render":
            raise ValueError(
                "Bread cutting requires native rendering for blade clearance and the loaf skin."
            )
        super().__init__(cfg)

    def _setup_scene(self, **kwargs: Any) -> None:
        body = self.cfg.robot.fpath or get_data_path(_BODY)
        self.sim = _NativeWorkbench(self.sim_cfg, self.task, body)

    def _setup_robot(self, **kwargs: Any):
        from ._w1_mpm_program import _W1Robot

        robot = _W1Robot(self.sim.demo, device=self.device)
        self.active_joint_ids = list(range(robot.dof))
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, (robot.dof,), dtype=np.float32
        )
        return robot

    def _init_sim_state(self, **kwargs: Any) -> None:
        pass

    def _get_sensor_obs(self, **kwargs: Any) -> TensorDict:
        return TensorDict({}, batch_size=[self.num_envs], device=self.device)

    def _initialize_episode(self, env_ids=None, **kwargs: Any) -> None:
        self._tcp_samples = None
        self._accepted = False

    def _before_episode_reset(self, env_ids: torch.Tensor, **kwargs: Any) -> None:
        self._close_program()

    def _step_action(self, action: Any) -> Any:
        if isinstance(action, ControllerAction):
            action = action.value
        command = (
            action["qpos"] if isinstance(action, (Mapping, TensorDictBase)) else action
        )
        qpos = torch.as_tensor(command).detach().cpu()
        if qpos.shape != (1, self.robot.dof) or not torch.isfinite(qpos).all():
            raise ValueError("Expected one finite joint-position row for W1.")
        self.sim.demo.control.set_target(qpos[0].numpy())
        return action

    def _advance_physics(self) -> None:
        self.sim.demo.world.update(self.physics_dt)

    def _update_sim_state(self, **kwargs: Any) -> None:
        demo = self.sim.demo
        demo.frame += 1
        demo.sim_time = demo.frame * demo.frame_dt
        if self._tcp_samples is not None and demo.frame <= len(self._tcp_samples):
            demo.targets = self._tcp_samples[demo.frame - 1]
            if demo.tracks_freely(demo.sim_time):
                error = np.linalg.norm(
                    demo.tcp_positions() - demo.targets, axis=1
                ).max()
                demo.peak_free_tcp_error = max(demo.peak_free_tcp_error, float(error))
            demo.after_step()
            demo.test_post_step()
        else:
            demo.check_finite()
        if self.task == "cut_bread" and not self.sim_cfg.headless:
            demo.publish_bread_skin()

    def _measure_completion(self) -> dict[str, Any]:
        demo = self.sim.demo
        if demo.frame != self._program_factory.steps:
            raise RuntimeError(
                f"Expected {self._program_factory.steps} control steps, got {demo.frame}."
            )
        result = _outcome(self.task, demo)
        self._accepted = True
        print(
            json.dumps(
                {
                    "task": self.task,
                    "execution": "task_program",
                    "validated": True,
                    **result,
                }
            ),
            flush=True,
        )
        return result

    def _guard_native_viewer(self, segment: DemoSegment) -> DemoSegment:
        if self.sim_cfg.headless:
            return segment

        def actions() -> Iterable[Any]:
            for action in segment.actions:
                if self.sim.demo.world.is_window_initialized():
                    yield action
                    continue
                self._tcp_samples = None
                if segment.abort_actions is not None:
                    yield from segment.abort_actions(
                        "Native viewer closed.", last_action_consumed=False
                    )
                return

        return replace(segment, actions=actions(), progress_total_steps=None)

    def create_demo_segments(self, **kwargs: Any) -> Iterable[DemoSegment]:
        """Yield Task Program commands for the common Gym episode executor."""
        self._close_program()
        adapter = self._program_factory.create_adapter(self)
        self._program_adapter = adapter
        try:
            bridge = adapter.create_bridge(
                adapter.compile(self._program_factory.program)
            )
            for segment in bridge.iter_segments():
                yield self._guard_native_viewer(segment)
        finally:
            if self._program_adapter is adapter:
                self._close_program()

    def is_task_success(self, **kwargs: Any) -> torch.Tensor:
        """Return the measured acceptance flag for the current episode."""
        return torch.tensor([self._accepted], dtype=torch.bool, device=self.device)

    def render(self) -> np.ndarray | None:
        """Return an owned RGB frame when Gym requests array rendering."""
        if self.render_mode == "rgb_array":
            return self.sim.render_rgb()
        return None

    def _close_program(self) -> None:
        if self._program_adapter is not None:
            self._program_adapter.close()
            self._program_adapter = None

    def close(self, *, exit_process: bool | None = None) -> None:
        """Release the program bridge before closing the native scene."""
        self._close_program()
        self._profiler.report()
        self.sim.destroy(exit_process=exit_process)
