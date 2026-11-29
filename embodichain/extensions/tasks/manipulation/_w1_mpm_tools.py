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

"""Workbenches and expert motions for W1-mounted scoop and roller tools."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import ModuleType
from typing import Any
import xml.etree.ElementTree as ET

import dexsim
import numpy as np
from scipy.spatial.transform import Rotation

__all__ = ["tool_example"]

_AXLE = "dough_roller_axle"
_ROLLER_RADIUS = 0.026
_TOOL_OFFSET = np.array((0.035, 0.0, -0.055))
_DOUGH_CENTER = (0.475, -0.24)
_SAND_CENTER = (0.518, -0.23)
_RECEIVER = (0.505, -0.037)
_SCOOP_PAN = (
    ((0.030, 0, 0), (0.137, 0.120, 0.003)),
    ((0.102, 0, -0.0004), (0.023, 0.120, 0.0015)),
    ((-0.036, 0, 0.023), (0.008, 0.120, 0.046)),
    ((0.031, -0.057, 0.021), (0.145, 0.006, 0.042)),
    ((0.031, 0.057, 0.021), (0.145, 0.006, 0.042)),
)


def _xyz(values: Any) -> str:
    return " ".join(f"{float(value):.9g}" for value in values)


def _link(
    robot: ET.Element, name: str, mass: float, inertia: tuple[float, float, float]
) -> ET.Element:
    link = ET.SubElement(robot, "link", name=name)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass", value=str(mass))
    ET.SubElement(
        inertial,
        "inertia",
        ixx=str(inertia[0]),
        iyy=str(inertia[1]),
        izz=str(inertia[2]),
        ixy="0",
        ixz="0",
        iyz="0",
    )
    return link


def _shape(
    link: ET.Element,
    center: tuple[float, float, float],
    shape: str,
    dimensions: dict[str, str],
    color: str,
    rpy: str = "0 0 0",
) -> None:
    for role in ("visual", "collision"):
        item = ET.SubElement(link, role)
        ET.SubElement(item, "origin", xyz=_xyz(center), rpy=rpy)
        ET.SubElement(ET.SubElement(item, "geometry"), shape, dimensions)
        if role == "visual":
            ET.SubElement(
                ET.SubElement(item, "material", name=f"{link.attrib['name']}_material"),
                "color",
                rgba=color,
            )


def _mount_tool(source: Path, task: str, tcp: np.ndarray) -> Path:
    """Write a task-scoped mount beside the materialized V030 robot source."""
    model = ET.parse(source)
    robot = model.getroot()
    mount = ET.SubElement(robot, "joint", name="mpm_tool_mount", type="fixed")
    ET.SubElement(mount, "parent", link="right_gripper_base")
    ET.SubElement(mount, "child", link="mpm_tool")
    # The inverse of the reference horizontal gripper frame points the tool along +X.
    grip_from_tool = Rotation.from_euler("y", -np.pi / 2)
    origin = tcp + grip_from_tool.apply(_TOOL_OFFSET)
    ET.SubElement(mount, "origin", xyz=_xyz(origin), rpy="0 -1.57079632679 0")
    tool = _link(robot, "mpm_tool", 0.25, (0.0003, 0.0006, 0.0007))
    if task == "scoop_sand":
        for center, size in _SCOOP_PAN:
            _shape(tool, center, "box", {"size": _xyz(size)}, "0.22 0.35 0.48 1")
    else:
        _shape(
            tool,
            (0.015, 0, 0.043),
            "box",
            {"size": "0.065 0.160 0.013"},
            "0.20 0.30 0.34 1",
        )
        for y in (-0.073, 0.073):
            _shape(
                tool,
                (0.03, y, 0.021),
                "box",
                {"size": "0.025 0.009 0.048"},
                "0.20 0.30 0.34 1",
            )
        joint = ET.SubElement(robot, "joint", name=_AXLE, type="continuous")
        ET.SubElement(joint, "parent", link="mpm_tool")
        ET.SubElement(joint, "child", link="dough_roller")
        ET.SubElement(joint, "origin", xyz="0.03 0 0")
        ET.SubElement(joint, "axis", xyz="0 1 0")
        ET.SubElement(joint, "limit", effort="0", velocity="40")
        roller = _link(robot, "dough_roller", 0.19, (0.00030, 0.000064, 0.00030))
        _shape(
            roller,
            (0, 0, 0),
            "cylinder",
            {"radius": str(_ROLLER_RADIUS), "length": "0.136"},
            "0.68 0.40 0.20 1",
            "-1.570796327 0 0",
        )
    path = source.with_name("w1_030_tool.urdf")
    model.write(path, encoding="unicode")
    return path


def _box_tray(
    scene: Any,
    builder: Any,
    name: str,
    center: tuple[float, float],
    half: tuple[float, float],
    z: float,
    height: float,
) -> None:
    x, y = center
    a, b = half
    color = (0.22, 0.34, 0.28)
    scene.add_box(builder, name + "_floor", (x, y, z + 0.004), (a, b, 0.004), color)
    for sign in (-1, 1):
        scene.add_box(
            builder,
            f"{name}_end_{sign}",
            (x + sign * a, y, z + height / 2),
            (0.006, b, height / 2),
            color,
        )
        scene.add_box(
            builder,
            f"{name}_side_{sign}",
            (x, y + sign * b, z + height / 2),
            (a, 0.006, height / 2),
            color,
        )


def _points(
    shape: tuple[int, int, int],
    spacing: float,
    center: tuple[float, float],
    floor: float,
) -> np.ndarray:
    grid = (np.indices(shape).reshape(3, -1).T + 0.5) * spacing
    grid += (*np.subtract(center, np.array(shape[:2]) * spacing / 2), floor)
    return grid.astype(np.float32)


def tool_example(reference: ModuleType, task: str) -> type:
    """Adapt the matching SDK's W1 controller to a scoop or rolling workbench."""
    from dexuni_w1_two_way_utils import (
        FINGER_OPEN,
        HORIZONTAL_GRIPPER,
        TABLE_Z,
        TCP,
        smoothstep,
    )

    class MountedTool(reference.W1MJMPMScene):
        material_name = "material"

        def __init__(self, world: Any, args: argparse.Namespace) -> None:
            args.w1_urdf = _mount_tool(args.w1_urdf, task, TCP)
            self.peak_lifted = 0.0
            self.axle_angles: list[float] = []
            super().__init__(world, args)
            self.particles = self.scene.get_mpm_particle_set(self.material_name)
            self.masses = 1.0 / self.particles.get_inverse_masses().numpy()
            self.total_mass = float(self.masses.sum(dtype=np.float64))

        @classmethod
        def mpm_option_overrides(cls) -> dict[str, Any]:
            return {
                "grid_padding": 34,
                "max_active_cell_count": 8192,
                "collider_basis": "pic128",
            }

        def add_points(
            self,
            builder: Any,
            points: np.ndarray,
            spacing: float,
            density: float,
            physics: Any,
        ) -> None:
            self.particle_count = len(points)
            self.radius = spacing / 2
            builder.add_mpm(
                dexsim.spawn.MPMDesc(
                    name=self.material_name,
                    positions=points,
                    particle_masses=density * spacing**3,
                    particle_radius=self.radius,
                    render_radius=self.radius,
                    physics=physics,
                    per_env=False,
                )
            )
            self.mpm_paths.append(self.material_name)

        def _sample(self, time: float) -> tuple[np.ndarray, float]:
            position, pitch = smoothstep(self.keyframes(), time)
            offset = Rotation.from_euler("y", pitch, degrees=True).apply(_TOOL_OFFSET)
            return np.array((self.home[0], position - offset)), float(pitch)

        def plan(self, time: float) -> tuple[np.ndarray, float]:
            return self._sample(time)[0], FINGER_OPEN

        def gripper_rotations(self, time: float) -> tuple[np.ndarray, np.ndarray]:
            pitch = self._sample(time)[1]
            right = Rotation.from_euler("y", pitch, degrees=True) * Rotation.from_quat(
                HORIZONTAL_GRIPPER
            )
            return HORIZONTAL_GRIPPER, right.as_quat()

        def test_post_step(self) -> None:
            self.check_finite()

        def check_mass(self) -> None:
            final_mass = 1.0 / self.particles.get_inverse_masses().numpy()
            if not np.array_equal(final_mass, self.masses):
                raise RuntimeError("Material point masses changed during the episode.")

    class ScoopSand(MountedTool):
        minimum_task_frames = 660

        @staticmethod
        def create_parser() -> argparse.ArgumentParser:
            parser = reference.W1MJMPMScene.add_arguments(
                argparse.ArgumentParser(description="Scoop sand with W1 V030."),
                num_frames=660,
            )
            parser.set_defaults(
                substeps=6,
                voxel_size=0.012,
                strain_basis="P0",
                mpm_solver="gs",
                iterations=36,
                rigid_iterations=45,
            )
            return parser

        def initial_targets(self) -> np.ndarray:
            return np.array(
                ((0.44, 0.23, TABLE_Z + 0.18), (0.41, _SAND_CENTER[1], TABLE_Z + 0.08))
            )

        def build_task(self, builder: Any) -> None:
            _box_tray(
                self, builder, "receiver", _RECEIVER, (0.115, 0.095), TABLE_Z, 0.062
            )
            self.add_box(
                builder,
                "sand_stop",
                (0.592, _SAND_CENTER[1], TABLE_Z + 0.029),
                (0.007, 0.073, 0.020),
                (0.32, 0.40, 0.34),
            )
            for sign in (-1, 1):
                self.add_box(
                    builder,
                    f"sand_rail_{sign}",
                    (0.49, _SAND_CENTER[1] + sign * 0.071, TABLE_Z + 0.022),
                    (0.104, 0.006, 0.022),
                    (0.32, 0.40, 0.34),
                )
            spacing = 0.0045
            self.add_points(
                builder,
                _points((12, 12, 11), spacing, _SAND_CENTER, TABLE_Z + 0.002),
                spacing,
                1450.0,
                dexsim.spawn.MPMPhysicsDesc(friction=0.60),
            )

        def keyframes(self) -> list[tuple[float, Any, float]]:
            x, y = _SAND_CENTER
            home = self.home[1] + _TOOL_OFFSET
            return [
                (0.0, home, 0),
                (1.0, (x - 0.171, y, TABLE_Z + 0.075), 0),
                (2.0, (x - 0.171, y, TABLE_Z + 0.002), 0),
                (4.2, (x - 0.052, y, TABLE_Z + 0.002), 0),
                (5.2, (x - 0.055, y, TABLE_Z + 0.051), -12),
                (6.0, (x - 0.065, y, TABLE_Z + 0.137), -20),
                (7.3, (0.432, _RECEIVER[1], TABLE_Z + 0.175), -20),
                (8.5, (0.432, _RECEIVER[1], TABLE_Z + 0.175), 63),
                (9.1, (0.432, _RECEIVER[1], TABLE_Z + 0.175), 63),
                (9.8, (0.411, _RECEIVER[1], TABLE_Z + 0.218), 0),
                (10.4, home, 0),
                (11.0, home, 0),
            ]

        def after_step(self) -> None:
            if 5.5 <= self.sim_time <= 7.3:
                q = self.mpm_positions(self.material_name)
                held = q[:, 2] > TABLE_Z + 0.085
                self.peak_lifted = max(
                    self.peak_lifted,
                    float(self.masses[held].sum(dtype=np.float64) / self.total_mass),
                )
            if self.frame % 60 == 0:
                print(
                    f"Scoop at {self.sim_time:.0f}s, peak lifted mass {self.peak_lifted:.1%}",
                    flush=True,
                )

        def measurements(self) -> dict[str, float]:
            q = self.mpm_positions(self.material_name)
            receiver = (
                (np.abs(q[:, 0] - _RECEIVER[0]) < 0.109)
                & (np.abs(q[:, 1] - _RECEIVER[1]) < 0.089)
                & (q[:, 2] >= TABLE_Z)
                & (q[:, 2] < TABLE_Z + 0.062)
            )
            source = (
                (np.abs(q[:, 1] - _SAND_CENTER[1]) < 0.083)
                & ((q[:, 0] > 0.365) & (q[:, 0] < 0.603))
                & (q[:, 2] >= TABLE_Z - 0.006)
                & (q[:, 2] < TABLE_Z + 0.09)
            )
            return {
                "peak_lifted_fraction": self.peak_lifted,
                "receiver_fraction": float(
                    self.masses[receiver].sum(dtype=np.float64) / self.total_mass
                ),
                "spill_fraction": float(
                    self.masses[~(receiver | source)].sum(dtype=np.float64)
                    / self.total_mass
                ),
            }

        def test_final(self) -> None:
            self.check_mass()
            result = self.measurements()
            if result["receiver_fraction"] < 0.60 or result["spill_fraction"] > 0.05:
                raise RuntimeError(
                    f"Sand delivery was outside the acceptance limits: {result}"
                )

    class RollDough(MountedTool):
        minimum_task_frames = 420

        @staticmethod
        def create_parser() -> argparse.ArgumentParser:
            parser = reference.W1MJMPMScene.add_arguments(
                argparse.ArgumentParser(description="Roll dough with W1 V030."),
                num_frames=420,
            )
            parser.set_defaults(
                substeps=6,
                voxel_size=0.009,
                strain_basis="P0",
                mpm_solver="gs",
                iterations=45,
                rigid_iterations=45,
            )
            return parser

        def initial_targets(self) -> np.ndarray:
            return np.array(
                ((0.46, 0.24, TABLE_Z + 0.18), (0.49, _DOUGH_CENTER[1], TABLE_Z + 0.08))
            )

        def build_task(self, builder: Any) -> None:
            self.robot_desc.newton_joint_drives[_AXLE] = dexsim.spawn.NewtonJointDesc(
                target_mode=0,
                target_ke=0,
                target_kd=0,
                damping=0.00015,
            )
            spacing = 0.0045
            points = _points((15, 13, 6), spacing, _DOUGH_CENTER, TABLE_Z + 0.001)
            xy = (points[:, :2] - _DOUGH_CENTER) / (0.033, 0.028)
            points = points[np.sum(xy**2, axis=1) <= 1]
            self.add_points(
                builder,
                points,
                spacing,
                1050.0,
                dexsim.spawn.MPMPhysicsDesc(
                    young_modulus=18000.0,
                    poisson_ratio=0.28,
                    damping=0.01,
                    friction=0.72,
                    yield_stress=300.0,
                    yield_pressure=2400.0,
                    tensile_yield_ratio=0.28,
                ),
            )

        def keyframes(self) -> list[tuple[float, Any, float]]:
            y = _DOUGH_CENTER[1]
            contact = TABLE_Z + _ROLLER_RADIUS
            home = self.home[1] + _TOOL_OFFSET
            return [
                (0.0, home, 0),
                (1.0, (0.348, y, contact + 0.018), 0),
                (3.0, (0.560, y, contact + 0.018), 0),
                (3.6, (0.560, y, contact + 0.010), 0),
                (5.6, (0.348, y, contact + 0.010), 0),
                (6.1, (0.365, y, contact + 0.11), 0),
                (7.0, home, 0),
            ]

        def after_step(self) -> None:
            if not self.axle_angles:
                self.axle_dof = next(
                    joint.dof_start
                    for joint in self.robot.joint_dof_layout
                    if joint.name.rsplit("/", 1)[-1] == _AXLE
                )
            self.axle_angles.append(float(self.robot.get_current_qpos()[self.axle_dof]))
            if self.frame % 60 == 0:
                print(f"Roll at {self.sim_time:.0f}s {self.measurements()}", flush=True)

        def measurements(self) -> dict[str, float]:
            q = self.mpm_positions(self.material_name)
            cell_size = 0.007
            occupied = set(
                map(tuple, np.floor((q[:, :2] - _DOUGH_CENTER) / cell_size).astype(int))
            )
            target_cells = np.indices((25, 19)).reshape(2, -1).T - (12, 9)
            normalized = (target_cells + 0.5) * cell_size / (0.058, 0.043)
            target = set(map(tuple, target_cells[(normalized**2).sum(axis=1) <= 1]))
            return {
                "thickness_mm": float(
                    (np.quantile(q[:, 2], 0.95) + self.radius - TABLE_Z) * 1000
                ),
                "footprint_iou": len(occupied & target) / len(occupied | target),
                "axle_travel_rad": float(np.ptp(np.unwrap(self.axle_angles))),
            }

        def test_final(self) -> None:
            self.check_mass()
            result = self.measurements()
            if not 8 <= result["thickness_mm"] <= 12 or result["footprint_iou"] < 0.75:
                raise RuntimeError(
                    f"Dough shape was outside the acceptance limits: {result}"
                )
            if result["axle_travel_rad"] < 0.2:
                raise RuntimeError(f"The passive roller did not rotate: {result}")

    return ScoopSand if task == "scoop_sand" else RollDough
