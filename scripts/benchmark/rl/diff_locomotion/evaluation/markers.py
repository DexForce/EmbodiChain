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
"""Velocity overlays for policy replays.

Straight arrows show planar motion, curved arrows show yaw rate. Blue
denotes the command and amber the measured velocity. Markers have no
colliders and cast no shadows.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

import numpy as np

__all__ = ["DexSimVelocityMarkers"]


def _revolve(profile: np.ndarray, segments: int = 20) -> tuple[np.ndarray, np.ndarray]:
    angles = np.arange(segments, dtype=np.float64) * (math.tau / segments)
    radius, height = profile.T
    vertices = np.stack(
        (
            radius[:, None] * np.cos(angles),
            radius[:, None] * np.sin(angles),
            np.broadcast_to(height[:, None], (len(height), segments)),
        ),
        axis=-1,
    ).reshape(-1, 3)
    faces = []
    for row in range(len(profile) - 1):
        for col in range(segments):
            a = row * segments + col
            b = row * segments + (col + 1) % segments
            faces.append((a, b, a + segments))
            faces.append((b, b + segments, a + segments))
    faces_arr = np.asarray(faces, dtype=np.int32)
    tri = vertices[faces_arr]
    area = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    return vertices.astype(np.float32), faces_arr[area > 1e-10]


def arrow_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Construct a unit arrow along the positive x axis.

    Returns:
        Vertices and triangle indices.
    """
    profile = np.array(
        [[0.0, 0.0], [0.028, 0.0], [0.028, 0.74], [0.082, 0.74], [0.0, 1.0]],
        dtype=np.float64,
    )
    verts, faces = _revolve(profile, segments=18)
    verts = verts[:, [2, 0, 1]].copy()
    return verts.astype(np.float32), faces.astype(np.int32)


def turn_arrow_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Construct the counterclockwise yaw indicator.

    Returns:
        Vertices and triangle indices for the curved arrow.
    """
    shaft = np.linspace(0.0, 1.55, 15)
    angle = np.r_[shaft, shaft[-1], 2.05]
    thickness = np.r_[np.full(len(shaft), 0.018), 0.052, 0.001]
    profile = np.arange(8) * (math.tau / 8)
    radius = 0.28 + thickness[:, None] * np.cos(profile)
    vertices = np.stack(
        (
            radius * np.cos(angle[:, None]),
            radius * np.sin(angle[:, None]),
            thickness[:, None] * np.sin(profile),
        ),
        axis=-1,
    ).reshape(-1, 3)
    faces = []
    for ring in range(len(angle) - 1):
        for i in range(8):
            a = 8 * ring + i
            b = 8 * ring + (i + 1) % 8
            faces.append((a, a + 8, b))
            faces.append((b, a + 8, b + 8))
    last = 8 * (len(angle) - 1)
    for i in range(1, 7):
        faces.append((0, i, i + 1))
        faces.append((last, last + i + 1, last + i))
    return vertices.astype(np.float32), np.asarray(faces, dtype=np.int32)


def _yaw_mat4(pos: Sequence[float], yaw: float, flip_x: bool = False) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)
    mat = np.eye(4, dtype=np.float32)
    if not flip_x:
        mat[0, 0], mat[0, 1] = c, -s
        mat[1, 0], mat[1, 1] = s, c
    else:
        # Rotate 180 deg around local X after yaw: reverses CCW arc into CW arc.
        mat[0, 0], mat[0, 1], mat[0, 2] = c, s, 0.0
        mat[1, 0], mat[1, 1], mat[1, 2] = s, -c, 0.0
        mat[2, 2] = -1.0
    mat[0, 3] = float(pos[0])
    mat[1, 3] = float(pos[1])
    mat[2, 3] = float(pos[2])
    return mat


def _spawn_overlay_mesh(
    scene: Any,
    prefix: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    color_rgba: tuple[float, float, float, float],
    *,
    render_mode: str = "scene",
) -> Any:
    from dexsim import spawn

    name = f"__nabla_marker_{prefix}_{uuid4().hex[:10]}"
    mat = spawn.MaterialDesc(
        name=f"{name}_mat",
        base_color=tuple(float(c) for c in color_rgba),
        unlit=True,
        alpha_mode="blend",
        depth_write=False,
        double_sided=True,
    )
    ren = spawn.RenderDesc.from_geometry(
        spawn.GeometryDesc.mesh(
            vertices=np.ascontiguousarray(vertices, dtype=np.float32),
            triangles=np.ascontiguousarray(faces, dtype=np.int32),
        ),
        render_mode=render_mode,
        cast_shadow=False,
        pickable=False,
        material=mat,
    )
    desc = spawn.MeshObjectDesc(
        name=name,
        renders=[ren],
        render_categories=0,
        physics=None,
        per_env=False,
    )
    return scene.add_mesh_object(desc, arena_name="default")


def _safe_remove(scene: Any, handles: list[Any]) -> None:
    for h in handles:
        try:
            if h is not None and h.is_valid:
                scene.remove_mesh_object(h.path)
        except Exception:
            pass
    handles.clear()


class DexSimVelocityMarkers:
    """Commanded vs measured velocity arrows above the robot (EmbodiChain style)."""

    BLUE = (0.05, 0.32, 0.95, 0.95)
    AMBER = (1.00, 0.46, 0.04, 0.95)

    def __init__(
        self, scene: Any, clearance: float = 0.85, *, smoothing: float = 0.15
    ) -> None:
        self._scene = scene
        self.clearance = float(clearance)
        self.half_life = float(max(0.0, smoothing))
        self._measured: np.ndarray | None = None
        self._anchor = np.zeros(3, dtype=np.float64)
        self._heading = 0.0
        self._visible = True

        av, af = arrow_mesh()
        tv, tf = turn_arrow_mesh()
        self._cmd_lin = _spawn_overlay_mesh(scene, "vel_cmd_lin", av, af, self.BLUE)
        self._obs_lin = _spawn_overlay_mesh(scene, "vel_obs_lin", av, af, self.AMBER)
        self._cmd_yaw = _spawn_overlay_mesh(scene, "vel_cmd_yaw", tv, tf, self.BLUE)
        self._obs_yaw = _spawn_overlay_mesh(scene, "vel_obs_yaw", tv, tf, self.AMBER)
        self._handles = [self._cmd_lin, self._obs_lin, self._cmd_yaw, self._obs_yaw]

    def set_visible(self, visible: bool) -> None:
        """Show or hide the complete overlay.

        Args:
            visible: Requested visibility of all four arrows.
        """
        self._visible = bool(visible)
        for h in self._handles:
            h.set_visible(self._visible)

    def update(
        self,
        root_pos: np.ndarray,
        root_yaw: float,
        measured_world_xy: np.ndarray,
        measured_yaw_rate: float,
        command_body: np.ndarray,
        elapsed: float | None = None,
    ) -> None:
        """Update the overlay at the current root pose.

        Args:
            root_pos: Root position in world coordinates.
            root_yaw: Heading in radians.
            measured_world_xy: Horizontal velocity in the world frame.
            measured_yaw_rate: Measured rotation rate in radians per second.
            command_body: Forward, lateral and yaw commands in the body frame.
            elapsed: Seconds since the last frame, or None to reset smoothing.
        """
        pos = np.asarray(root_pos, dtype=np.float64).reshape(3)
        vel = np.array(
            [
                float(measured_world_xy[0]),
                float(measured_world_xy[1]),
                float(measured_yaw_rate),
            ],
            dtype=np.float64,
        )
        cmd = np.asarray(command_body, dtype=np.float64).reshape(3)

        if elapsed is None or self._measured is None or self.half_life <= 0.0:
            self._measured = vel.copy()
            self._anchor[:] = pos
            self._heading = float(root_yaw)
        else:
            blend = -math.expm1(-math.log(2.0) * float(elapsed) / self.half_life)
            self._anchor[:2] += self._measured[:2] * float(elapsed)
            self._anchor += blend * (pos - self._anchor)
            self._measured += blend * (vel - self._measured)
            self._heading += blend * math.remainder(
                float(root_yaw) - self._heading, math.tau
            )

        vx, vy, wz_obs = self._measured
        heading = self._heading
        cmd_speed = math.hypot(cmd[0], cmd[1])
        obs_speed = math.hypot(vx, vy)
        cmd_heading = (
            heading + math.atan2(cmd[1], cmd[0]) if cmd_speed > 1e-5 else heading
        )
        obs_heading = math.atan2(vy, vx) if obs_speed > 1e-5 else heading

        def _set_lin(handle: Any, z_off: float, yaw: float, speed: float) -> None:
            origin = self._anchor + np.array([0.0, 0.0, self.clearance + z_off])
            length = max(1e-4, 0.85 * speed)
            width = min(0.65, 2.0 * length)
            handle.set_world_pose(_yaw_mat4(origin, yaw, flip_x=False))
            handle.set_scale(float(length), float(width), float(width))

        def _set_yaw(handle: Any, z_off: float, rate: float) -> None:
            origin = self._anchor + np.array([0.0, 0.0, self.clearance + z_off])
            scale = float(np.clip(abs(rate), 1e-4, 1.9))
            handle.set_world_pose(_yaw_mat4(origin, heading, flip_x=(rate < 0.0)))
            handle.set_scale(scale, scale, scale)

        _set_lin(self._cmd_lin, 0.10, cmd_heading, cmd_speed)
        _set_lin(self._obs_lin, 0.00, obs_heading, obs_speed)
        _set_yaw(self._cmd_yaw, 0.34, float(cmd[2]))
        _set_yaw(self._obs_yaw, 0.24, float(wz_obs))

    def close(self) -> None:
        """Remove overlay handles from the scene."""
        _safe_remove(self._scene, self._handles)
